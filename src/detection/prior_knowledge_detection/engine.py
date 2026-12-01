import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.detection.data import BalancedSampler, MammoDetectionDataset, collate, load_records
from src.detection.engine import DetectionTrainer, seed_worker
from src.detection.model import ModelEMA, build_model, build_optimizer, pixel_normalizer, to_hf_labels, warmup_cosine
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig
from src.detection.prior_knowledge_detection.data import ZoneMaskDataset, ZoneWeightedDataset
from src.detection.prior_knowledge_detection.folds import assign_folds, prior_splits
from src.detection.prior_knowledge_detection.losses import enable_box_weighted_loss
from src.detection.prior_knowledge_detection.mil import BiradsWeightedSampler, compute_mil_loss, load_image_birads
from src.detection.prior_knowledge_detection.zone_copypaste import (
    ZoneCopyPasteDataset,
    ZoneCopyPasteSampler,
    build_or_load_zone_copypaste_cache,
)
from src.detection.prior_knowledge_detection.zone_seg import ZoneSegDetector
from src.detection.prior_knowledge_detection.zones import load_box_weights
from src.detection.torchvision_models import TORCHVISION_PREFIX

EXTRA_TARGET_KEYS = ("box_weights", "zone_mask")


def build_prior_model(cfg: PriorDetectionConfig) -> torch.nn.Module:
    if cfg.lever == "zone_seg":
        arch = cfg.model_name.removeprefix(TORCHVISION_PREFIX)
        model = ZoneSegDetector.from_coco(arch, len(cfg.class_names), cfg.canvas_hw)
        model.zone_seg_weight = cfg.zone_seg_weight
        return model
    model = build_model(cfg)
    if cfg.lever == "zone_loss":
        enable_box_weighted_loss(model)
    return model


class PriorDetectionTrainer(DetectionTrainer):
    def __init__(self, cfg: PriorDetectionConfig) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda")
        self.amp_dtype = getattr(torch, cfg.amp_dtype)
        self.run_dir = cfg.run_dir
        self.models_dir = self.run_dir / "models"
        self.metrics_dir = self.run_dir / "metrics"
        self.plots_dir = self.run_dir / "plots"
        for directory in (self.models_dir, self.metrics_dir, self.plots_dir):
            directory.mkdir(parents=True, exist_ok=True)
        cfg.save(self.run_dir / "config.json")
        self.split_metrics: dict[str, dict] = {}

        records = load_records(cfg)
        self.splits = prior_splits(records, cfg)
        self._log_split_summary()
        self._save_folds(records)
        self.birads_map = load_image_birads(cfg.csv_path) if (cfg.mil_loss_weight > 0 or cfg.birads2_sample_weight != 1.0) else {}
        self.zone_cp_cache = None
        if cfg.zone_copypaste_ratio > 0:
            cache_path = Path(cfg.zone_copypaste_cache or (self.run_dir / "zone_copypaste_cache.pkl"))
            zmodel_path = Path(cfg.zone_copypaste_zone_model) if cfg.zone_copypaste_zone_model else None
            self.zone_cp_cache = build_or_load_zone_copypaste_cache(
                self.splits["train"], cfg.image_root, cfg.class_names, cache_path, cfg.seed, zmodel_path
            )
            self.train_sampler = ZoneCopyPasteSampler(
                self.splits["train"], cfg.neg_per_pos, cfg.seed, cfg.zone_copypaste_ratio, set(self.zone_cp_cache["target_sites"])
            )
            print(
                f"zone_copypaste active: {len(self.zone_cp_cache['lesion_bank'])} lesions, "
                f"{len(self.zone_cp_cache['target_sites'])} target normals | per epoch: "
                f"real_pos={len(self.train_sampler.positives)} synth_pos={self.train_sampler.num_synthetic} "
                f"pure_neg={self.train_sampler.num_pure_negatives}"
            )
        elif cfg.birads2_sample_weight != 1.0:
            self.train_sampler = BiradsWeightedSampler(
                self.splits["train"], cfg.neg_per_pos, cfg.seed, self.birads_map, cfg.birads2_sample_weight
            )
            print(
                f"birads2_sampler active: pos={len(self.train_sampler.positives)} neg/ep={self.train_sampler.num_negatives} "
                f"(pool={len(self.train_sampler.negatives)}, birads2={self.train_sampler.birads2_neg_count}, "
                f"birads2_w={cfg.birads2_sample_weight})"
            )
        else:
            self.train_sampler = BalancedSampler(self.splits["train"], cfg.neg_per_pos, cfg.seed)
        if cfg.mil_loss_weight > 0:
            tr = self.splits["train"]
            b = tr.image_id.map(self.birads_map).fillna("")
            n_pos = int(tr.is_positive.sum())
            n_b2 = int((~tr.is_positive & (b == "BI-RADS 2")).sum())
            n_b1 = int((~tr.is_positive & (b == "BI-RADS 1")).sum())
            n_mask = int((~tr.is_positive & ~b.isin(["BI-RADS 1", "BI-RADS 2"])).sum())
            print(
                f"mil_loss active: w={cfg.mil_loss_weight} topk={cfg.mil_topk} temp={cfg.mil_temp} "
                f"birads2_w={cfg.birads2_mil_weight} | train pos={n_pos} b1_neg={n_b1} b2_neg={n_b2} masked={n_mask}"
            )
        self.train_loader = self._loader("train", sampler=self.train_sampler, augment=cfg.augment)
        self.val_loader = self._loader("val")
        self._log_lever_targets()

        self.model = build_prior_model(cfg).to(self.device)
        self.normalize = pixel_normalizer(cfg)
        self.ema = ModelEMA(self.model, cfg.ema_decay)
        self.optimizer = build_optimizer(self.model, cfg)
        self.steps_per_epoch = math.ceil(self._batches_per_epoch() / cfg.grad_accum_steps)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            warmup_cosine(cfg.epochs * self.steps_per_epoch, cfg.warmup_steps, cfg.min_lr_ratio),
        )

    def _dataset(self, split: str, augment: bool) -> Dataset:
        records, cfg = self.splits[split], self.cfg
        if split == "train" and self.zone_cp_cache is not None:
            calc_id = cfg.class_names.index("Calcification") if "Calcification" in cfg.class_names else -1
            return ZoneCopyPasteDataset(
                records, cfg.image_root, cfg.canvas_hw, augment, cfg.input_mode, self.zone_cp_cache,
                fz_prob=cfg.zone_copypaste_fz_prob, max_bg_diff=cfg.zone_copypaste_max_bg_diff, calc_label_id=calc_id,
            )
        if split == "train" and cfg.lever == "zone_loss":
            return ZoneWeightedDataset(records, cfg.image_root, cfg.canvas_hw, augment, load_box_weights(cfg))
        if split == "train" and cfg.lever == "zone_seg":
            return ZoneMaskDataset(records, cfg.image_root, cfg.canvas_hw, augment, cfg.zone_mask_dir)
        return MammoDetectionDataset(records, cfg.image_root, cfg.canvas_hw, augment, cfg.input_mode)

    def _loader(self, split: str, sampler: BalancedSampler | None = None, augment: bool = False) -> DataLoader:
        return DataLoader(
            self._dataset(split, augment),
            batch_size=self.cfg.batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            collate_fn=collate,
            pin_memory=True,
            persistent_workers=self.cfg.num_workers > 0,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(self.cfg.seed),
        )

    def _save_folds(self, records) -> None:
        if self.cfg.fold is None:
            return
        training = records[records.split == "training"]
        assign_folds(training, self.cfg.num_folds, self.cfg.seed).to_csv(self.run_dir / "folds.csv")

    def _log_lever_targets(self) -> None:
        dataset = self.train_loader.dataset
        if isinstance(dataset, ZoneWeightedDataset):
            weights = np.concatenate(dataset.box_weights)
            summary = {str(float(v)): int((weights == v).sum()) for v in np.unique(weights)}
        elif isinstance(dataset, ZoneMaskDataset):
            positive = dataset.records.is_positive.to_numpy()
            summary = {
                "positive_images_with_mask": int((dataset.has_mask & positive).sum()),
                "positive_images": int(positive.sum()),
                "negative_images_with_mask": int((dataset.has_mask & ~positive).sum()),
            }
        else:
            return
        (self.run_dir / "lever_targets.json").write_text(json.dumps(summary, indent=2))
        print(f"lever {self.cfg.lever} targets: {summary}")

    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        self.train_sampler.set_epoch(epoch)
        self.optimizer.zero_grad(set_to_none=True)
        totals: dict[str, float] = {}
        num_batches = self._batches_per_epoch()
        progress = tqdm(self.train_loader, total=num_batches, desc=f"epoch {epoch + 1}/{self.cfg.epochs}")
        for batch_idx, (images, targets) in enumerate(progress):
            if batch_idx >= num_batches:
                break
            labels = to_hf_labels(targets, self.cfg.canvas_hw, self.device)
            for label, target in zip(labels, targets):
                label.update({k: target[k].to(self.device) for k in EXTRA_TARGET_KEYS if k in target})
            with torch.autocast("cuda", dtype=self.amp_dtype):
                outputs = self.model(pixel_values=self.normalize(images.to(self.device, non_blocking=True)), labels=labels)
            total_loss = outputs.loss
            loss_dict = dict(outputs.loss_dict)
            if self.cfg.mil_loss_weight > 0:
                if getattr(outputs, "logits", None) is None:
                    raise RuntimeError("mil_loss_weight > 0 requires model outputs to include .logits")
                mil = compute_mil_loss(
                    outputs.logits, targets, self.splits["train"], self.birads_map,
                    self.cfg.mil_topk, self.cfg.mil_temp, self.cfg.birads2_mil_weight,
                    denoising_meta_values=getattr(outputs, "denoising_meta_values", None),
                )
                total_loss = total_loss + self.cfg.mil_loss_weight * mil
                loss_dict["mil"] = mil.detach()
            if not torch.isfinite(total_loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch + 1} batch {batch_idx}: {loss_dict}")
            (total_loss / self.cfg.grad_accum_steps).backward()

            if (batch_idx + 1) % self.cfg.grad_accum_steps == 0 or batch_idx + 1 == num_batches:
                self._optimizer_step()

            losses = {"loss": total_loss.item(), **{k: v.item() for k, v in loss_dict.items()}}
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + value
            progress.set_postfix(loss=f"{losses['loss']:.3f}", lr=f"{self.scheduler.get_last_lr()[0]:.2e}")
        return {key: value / num_batches for key, value in totals.items()}
