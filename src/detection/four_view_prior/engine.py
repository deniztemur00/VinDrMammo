import json
import math
import time

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.detection.data import load_records
from src.detection.engine import DetectionTrainer, seed_worker
from src.detection.four_view_prior.config import FourViewConfig
from src.detection.four_view_prior.data import FourViewDataset, StudySampler, collate_studies, load_nipples
from src.detection.four_view_prior.model import FourViewDetector
from src.detection.four_view_prior.roi_fusion import ROIFusionDetector
from src.detection.metrics import compute_metrics
from src.detection.model import ModelEMA, build_optimizer, class_agnostic_nms, to_hf_labels, warmup_cosine
from src.detection.prior_knowledge_detection.folds import prior_splits
from src.detection.torchvision_models import TORCHVISION_PREFIX


def study_geometry(targets: list[dict], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "nipples": torch.stack([t["nipple"] for t in targets]).to(device),
        "mm_per_px": torch.tensor([t["mm_per_px"] for t in targets], device=device),
        "present": torch.tensor([t["present"] for t in targets], device=device),
        "usable": torch.tensor([t["present"] and t["nipple_valid"] for t in targets], device=device),
    }


class FourViewTrainer(DetectionTrainer):
    def __init__(self, cfg: FourViewConfig) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda")
        self.amp_dtype = getattr(torch, cfg.amp_dtype)
        self.run_dir = cfg.run_dir
        self.models_dir = self.run_dir / "models"
        self.metrics_dir = self.run_dir / "metrics"
        for directory in (self.models_dir, self.metrics_dir):
            directory.mkdir(parents=True, exist_ok=True)
        cfg.save(self.run_dir / "config.json")

        self.splits = prior_splits(load_records(cfg), cfg)
        nipples = load_nipples()
        self.datasets = {
            name: FourViewDataset(records, cfg.image_root, cfg.canvas_hw, name == "train" and cfg.augment, nipples)
            for name, records in self.splits.items()
        }
        self._log_split_summary()
        self.train_sampler = StudySampler(self.datasets["train"].studies, cfg.negative_study_ratio, cfg.seed)
        self.train_loader = self._study_loader("train", self.train_sampler)
        self.val_loader = self._study_loader("val")

        detector = ROIFusionDetector if cfg.fusion and cfg.fusion_mode == "roi" else FourViewDetector
        self.model = detector.from_config(cfg, cfg.model_name.removeprefix(TORCHVISION_PREFIX)).to(self.device)
        self.ema = ModelEMA(self.model, cfg.ema_decay)
        self.optimizer = build_optimizer(self.model, cfg)
        self.steps_per_epoch = math.ceil(self._batches_per_epoch() / cfg.grad_accum_steps)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, warmup_cosine(cfg.epochs * self.steps_per_epoch, cfg.warmup_steps, cfg.min_lr_ratio)
        )

    def _study_loader(self, split: str, sampler: StudySampler | None = None) -> DataLoader:
        return DataLoader(
            self.datasets[split],
            batch_size=self.cfg.batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=self.cfg.num_workers,
            collate_fn=collate_studies,
            pin_memory=True,
            persistent_workers=self.cfg.num_workers > 0,
            worker_init_fn=seed_worker,
            generator=torch.Generator().manual_seed(self.cfg.seed),
        )

    def _log_split_summary(self) -> None:
        summary = {}
        for name, dataset in self.datasets.items():
            studies = dataset.studies
            summary[name] = {
                "studies": len(studies), "positive_studies": int(studies.is_positive.sum()),
                "images": len(dataset.records), "positive_images": int(dataset.records.is_positive.sum()),
                "missing_view_slots": int((studies[["L-CC", "L-MLO", "R-CC", "R-MLO"]] < 0).sum().sum()),
            }
        (self.run_dir / "splits.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))

    def fit(self) -> None:
        for epoch in range(self.cfg.epochs):
            start = time.time()
            losses = self.train_one_epoch(epoch)
            last = epoch + 1 == self.cfg.epochs
            metrics = self.evaluate_split("val")[0] if last or (epoch + 1) % self.cfg.eval_every == 0 else {}
            self._log(epoch, losses, metrics, time.time() - start)
            self.ema.module.save_pretrained(self.models_dir / "last")

    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        self.train_sampler.set_epoch(epoch)
        self.optimizer.zero_grad(set_to_none=True)
        totals: dict[str, float] = {}
        num_batches = self._batches_per_epoch()
        for batch_idx, (images, targets) in enumerate(self.train_loader):
            if batch_idx >= num_batches:
                break
            labels = to_hf_labels(targets, self.cfg.canvas_hw, self.device)
            with torch.autocast("cuda", dtype=self.amp_dtype):
                outputs = self.model(images.to(self.device, non_blocking=True), labels, study_geometry(targets, self.device))
            if not torch.isfinite(outputs.loss):
                self._fail_fast(epoch, batch_idx, targets, outputs.loss_dict)
            (outputs.loss / self.cfg.grad_accum_steps).backward()
            if (batch_idx + 1) % self.cfg.grad_accum_steps == 0 or batch_idx + 1 == num_batches:
                self._optimizer_step()
            for key, value in {"loss": outputs.loss.item(), **{k: v.item() for k, v in outputs.loss_dict.items()}}.items():
                totals[key] = totals.get(key, 0.0) + value
        return {key: value / num_batches for key, value in totals.items()}

    def _fail_fast(self, epoch: int, batch_idx: int, targets: list[dict], losses: dict) -> None:
        records = self.datasets["train"].records
        images = [records.image_id.iloc[t["index"]] for t in targets if t["present"]]
        report = {"epoch": epoch + 1, "batch": batch_idx, "images": images, "losses": {k: v.item() for k, v in losses.items()}}
        (self.run_dir / "non_finite_loss.json").write_text(json.dumps(report, indent=2))
        raise RuntimeError(f"non-finite loss at epoch {epoch + 1}, batch {batch_idx}: {report}")

    @torch.no_grad()
    def evaluate_split(self, split: str) -> tuple[dict[str, float], list[dict]]:
        model = self.ema.module.eval()
        predictions, ground_truths = [], []
        for images, targets in self.val_loader if split == "val" else self._study_loader(split):
            with torch.autocast("cuda", dtype=self.amp_dtype):
                batch_preds = model.predict(images.to(self.device, non_blocking=True), study_geometry(targets, self.device))
            batch_preds = [class_agnostic_nms(p, self.cfg.agnostic_nms_iou) for p in batch_preds]
            for target, pred in zip(targets, batch_preds):
                if target["present"]:
                    predictions.append(dict(target, **pred))
                    ground_truths.append({"boxes": target["boxes"], "labels": target["labels"]})
        metrics = compute_metrics(predictions, ground_truths, self.cfg.class_names, self.cfg.froc_iou)
        return metrics, predictions

    def report(self, split: str = "val") -> None:
        metrics, predictions = self.evaluate_split(split)
        for prediction in predictions:
            if prediction["flipped"]:
                raise RuntimeError("evaluation views must not be flipped")
        (self.metrics_dir / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2))
        self._predictions_frame(predictions, self.datasets[split].records).to_csv(
            self.metrics_dir / f"{split}_predictions.csv", index=False
        )
        print(f"{split}: map50={metrics['map50']:.4f} froc@0.5={metrics['froc@0.5']:.4f} froc@1.0={metrics['froc@1.0']:.4f}")

    def _log(self, epoch: int, losses: dict, metrics: dict, seconds: float) -> None:
        row = {"epoch": epoch + 1, "seconds": round(seconds, 1), "lr": max(self.scheduler.get_last_lr()),
               **{f"train/{k}": v for k, v in losses.items()}, **{f"val/{k}": v for k, v in metrics.items()}}
        if isinstance(self.model, ROIFusionDetector):
            refiner = self.model.refiner
            row.update({f"ipsi/{k}": v for k, v in refiner.ipsilateral_bias.describe().items()})
            row.update({f"contra/{k}": v for k, v in refiner.contralateral_bias.describe().items()})
        if self.model.fusion is not None:
            kernel = self.model.fusion.kernel
            row.update({"kernel/mu_mm": kernel.mu.item(), "kernel/sigma_mm": kernel.log_sigma.exp().item(),
                        "kernel/nu": 1 + kernel.log_nu_minus_one.exp().item()})
        history = self.metrics_dir / "history.csv"
        frame = pd.DataFrame([row])
        if history.exists():
            frame = pd.concat([pd.read_csv(history), frame], ignore_index=True)
        frame.to_csv(history, index=False)
        summary = f" map50={metrics['map50']:.4f} froc@1.0={metrics['froc@1.0']:.4f}" if metrics else ""
        print(f"epoch {epoch + 1}: loss={losses['loss']:.4f}{summary} ({seconds / 60:.1f} min)")
