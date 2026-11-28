import math

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from src.detection.data import BalancedSampler, load_records
from src.detection.metrics import compute_metrics, froc_recalls
from src.detection.model import ModelEMA, build_optimizer, pixel_normalizer, to_hf_labels, warmup_cosine
from src.detection.prior_knowledge_detection.engine import PriorDetectionTrainer
from src.detection.prior_knowledge_detection.folds import prior_splits
from src.detection.second_look.config import SecondLookConfig
from src.detection.second_look.data import SecondLookDataset, load_mm_per_px, without_native
from src.detection.second_look.hard_negatives import HardNormalSampler
from src.detection.second_look.model import SecondLookDetector
from src.detection.second_look.sampling import RoiSampler

AGNOSTIC_RATES = (0.5, 1.0)
TRAIN_LOG_KEYS = (
    "loss", "classification", "bbox_regression", "second_look", "roi_positive_fraction", "roi_ignored_fraction", "roi_positive_probability", "roi_negative_probability",
)
MINING_LOG_KEYS = ("normals_seen_fraction", "normal_hardness_all", "normal_hardness_mined")


def gt_side_mm(records: pd.DataFrame, mm_per_px: np.ndarray) -> torch.Tensor:
    sides = [
        (boxes[:, 2:] - boxes[:, :2]).max(axis=1) * spacing
        for boxes, spacing in zip(records.boxes, mm_per_px) if len(boxes)
    ]
    return torch.from_numpy(np.concatenate(sides).astype(np.float32))


def stage2_param_groups(module: torch.nn.Module, cfg: SecondLookConfig) -> list[dict]:
    decay = [p for p in module.parameters() if p.requires_grad and p.ndim > 1]
    no_decay = [p for p in module.parameters() if p.requires_grad and p.ndim <= 1]
    return [{"params": decay, "weight_decay": cfg.stage2_weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


class SecondLookTrainer(PriorDetectionTrainer):
    def __init__(self, cfg: SecondLookConfig) -> None:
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
        self.mm_per_px = {name: load_mm_per_px(cfg.spacing_csv, split.image_id) for name, split in self.splits.items()}
        self._log_split_summary()
        self._save_folds(records)
        if cfg.normal_mining > 0:
            self.train_sampler = HardNormalSampler(self.splits["train"], cfg.neg_per_pos, cfg.seed, cfg.normal_mining)
        else:
            self.train_sampler = BalancedSampler(self.splits["train"], cfg.neg_per_pos, cfg.seed)
        self.train_loader = self._loader("train", sampler=self.train_sampler, augment=cfg.augment)
        self.val_loader = self._loader("val")

        self.model = SecondLookDetector(cfg, pretrained=True).to(self.device)
        self.model.sampler = RoiSampler(cfg, gt_side_mm(self.splits["train"], self.mm_per_px["train"]).to(self.device))
        self.normalize = pixel_normalizer(cfg)
        self.ema = ModelEMA(self.model, cfg.ema_decay)
        self.optimizer = build_optimizer(self.model.model, cfg)
        self.stage2_optimizer = torch.optim.AdamW(stage2_param_groups(self.model.second_look, cfg), lr=cfg.stage2_lr)
        self.steps_per_epoch = math.ceil(self._batches_per_epoch() / cfg.grad_accum_steps)
        schedule = warmup_cosine(cfg.epochs * self.steps_per_epoch, cfg.warmup_steps, cfg.min_lr_ratio)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedule)
        stage2_epochs = cfg.stage2_epochs or cfg.epochs
        stage2_schedule = warmup_cosine(stage2_epochs * self.steps_per_epoch, cfg.warmup_steps, cfg.min_lr_ratio)
        self.stage2_scheduler = torch.optim.lr_scheduler.LambdaLR(self.stage2_optimizer, stage2_schedule)

    def _stateful_parts(self) -> dict:
        parts = {**super()._stateful_parts(), "stage2_optimizer": self.stage2_optimizer, "stage2_scheduler": self.stage2_scheduler}
        return parts | ({"train_sampler": self.train_sampler} if self.cfg.normal_mining > 0 else {})

    def _dataset(self, split: str, augment: bool) -> Dataset:
        cfg = self.cfg
        return SecondLookDataset(self.splits[split], cfg.image_root, cfg.canvas_hw, augment, self.mm_per_px[split])

    def native_inputs(self, targets: list[dict]) -> tuple[list[torch.Tensor], torch.Tensor, list[float]]:
        natives = [t["native"].to(self.device, non_blocking=True) for t in targets]
        scales = torch.stack([t["native_scale"] for t in targets]).to(self.device)
        return natives, scales, [t["mm_per_px"] for t in targets]

    def stage2_active(self, epoch: int) -> bool:
        return self.cfg.stage2_epochs is None or epoch < self.cfg.stage2_epochs

    def set_stage2_trainable(self, trainable: bool) -> None:
        self.model.second_look_trainable = trainable
        self.model.second_look.train(trainable).requires_grad_(trainable)

    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        self.set_stage2_trainable(self.stage2_active(epoch))
        self.train_sampler.set_epoch(epoch)
        self.optimizer.zero_grad(set_to_none=True)
        self.stage2_optimizer.zero_grad(set_to_none=True)
        totals: dict[str, float] = {}
        num_batches = self._batches_per_epoch()
        progress = tqdm(self.train_loader, total=num_batches, desc=f"epoch {epoch + 1}/{self.cfg.epochs}")
        for batch_idx, (images, targets) in enumerate(progress):
            if batch_idx >= num_batches:
                break
            outputs = self.forward_batch(images, targets)
            if not torch.isfinite(outputs.loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch + 1} batch {batch_idx}: {outputs.loss_dict}")
            (outputs.loss / self.cfg.grad_accum_steps).backward()

            if (batch_idx + 1) % self.cfg.grad_accum_steps == 0 or batch_idx + 1 == num_batches:
                self._optimizer_step()

            if self.cfg.normal_mining > 0:
                self.train_sampler.update([t["index"] for t in targets], outputs.image_scores.cpu().numpy())
            losses = {"loss": outputs.loss.item(), **{k: v.item() for k, v in outputs.loss_dict.items()}, **outputs.stats}
            for key, value in losses.items():
                if not math.isnan(value):
                    totals[key] = totals.get(key, 0.0) + value
            progress.set_postfix(loss=f"{losses['loss']:.3f}", roi=f"{losses.get('second_look', float('nan')):.3f}")
        averages = {key: value / num_batches for key, value in totals.items()}
        return averages | (self.train_sampler.statistics() if self.cfg.normal_mining > 0 else {})

    def forward_batch(self, images: torch.Tensor, targets: list[dict]):
        labels = to_hf_labels(targets, self.cfg.canvas_hw, self.device)
        natives, scales, mm_per_px = self.native_inputs(targets)
        with torch.autocast("cuda", dtype=self.amp_dtype):
            pixel_values = self.normalize(images.to(self.device, non_blocking=True))
            return self.model(pixel_values=pixel_values, labels=labels, natives=natives, native_scales=scales, mm_per_px=mm_per_px)

    def _optimizer_step(self) -> None:
        pairs = [(self.optimizer, self.scheduler)]
        if self.model.second_look_trainable:
            pairs.append((self.stage2_optimizer, self.stage2_scheduler))
        for optimizer, scheduler in pairs:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
        self.ema.update(self.model)

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module, loader) -> tuple[dict[str, float], list[dict], list[dict]]:
        model.eval()
        predictions, ground_truths = [], []
        for images, targets in tqdm(loader, desc="eval", leave=False):
            natives, scales, mm_per_px = self.native_inputs(targets)
            with torch.autocast("cuda", dtype=self.amp_dtype):
                batch = model.predict(self.normalize(images.to(self.device, non_blocking=True)), natives, scales, mm_per_px)
            predictions += [dict(without_native(t), **p) for t, p in zip(targets, batch)]
            ground_truths += [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
        metrics = compute_metrics(predictions, ground_truths, self.cfg.class_names, self.cfg.froc_iou)
        metrics.update(self._agnostic_metrics(predictions, ground_truths))
        return metrics, predictions, ground_truths

    def _agnostic_metrics(self, predictions: list[dict], ground_truths: list[dict]) -> dict[str, float]:
        gt_boxes = [g["boxes"] for g in ground_truths]
        stage1 = [{**p, "scores": p["stage1_scores"]} for p in predictions]
        metrics = {}
        for name, preds in (("agnostic", predictions), ("agnostic_stage1", stage1)):
            recalls = froc_recalls(preds, gt_boxes, self.cfg.froc_iou)
            metrics.update({f"{name}/froc@{rate}": recalls[rate] for rate in AGNOSTIC_RATES})
        return metrics

    def _log_epoch(self, epoch: int, losses: dict, metrics: dict, seconds: float) -> None:
        # history.csv is appended without a header, so every epoch must log the same columns in the same order
        keys = TRAIN_LOG_KEYS + (MINING_LOG_KEYS if self.cfg.normal_mining > 0 else ())
        losses = {key: losses.get(key, float("nan")) for key in keys}
        super()._log_epoch(epoch, losses, metrics, seconds)
        print(
            f"  second_look={losses.get('second_look', float('nan')):.4f} "
            f"pos_p={losses.get('roi_positive_probability', float('nan')):.3f} "
            f"neg_p={losses.get('roi_negative_probability', float('nan')):.3f} | agnostic froc@0.5/1.0 "
            f"fused {metrics['agnostic/froc@0.5']:.4f}/{metrics['agnostic/froc@1.0']:.4f} "
            f"stage1 {metrics['agnostic_stage1/froc@0.5']:.4f}/{metrics['agnostic_stage1/froc@1.0']:.4f}"
        )
