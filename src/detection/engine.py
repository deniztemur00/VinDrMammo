import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.detection.config import DetectionConfig
from src.detection.data import BalancedSampler, MammoDetectionDataset, collate, load_records, split_records
from src.detection.metrics import compute_curves, compute_metrics, froc_recalls
from src.detection.model import (
    ModelEMA,
    build_model,
    build_optimizer,
    class_agnostic_nms,
    pixel_normalizer,
    postprocess,
    to_hf_labels,
    warmup_cosine,
)
from src.detection.plots import (
    plot_examples,
    plot_froc,
    plot_image_roc,
    plot_metrics_table,
    plot_precision_recall,
    plot_training_history,
)

EXAMPLES_PER_GROUP = 4
RESUME_FILE = "resume.pt"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


class DetectionTrainer:
    def __init__(self, cfg: DetectionConfig) -> None:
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

        self.splits = split_records(load_records(cfg), cfg)
        self._log_split_summary()
        self.train_sampler = BalancedSampler(self.splits["train"], cfg.neg_per_pos, cfg.seed)
        self.train_loader = self._loader("train", sampler=self.train_sampler, augment=self.cfg.augment)
        self.val_loader = self._loader("val")

        self.model = build_model(cfg).to(self.device)
        self.normalize = pixel_normalizer(cfg)
        self.ema = ModelEMA(self.model, cfg.ema_decay)
        self.optimizer = build_optimizer(self.model, cfg)
        self.steps_per_epoch = math.ceil(self._batches_per_epoch() / cfg.grad_accum_steps)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            warmup_cosine(cfg.epochs * self.steps_per_epoch, cfg.warmup_steps, cfg.min_lr_ratio),
        )

    def _loader(self, split: str, sampler: BalancedSampler | None = None, augment: bool = False) -> DataLoader:
        dataset = MammoDetectionDataset(self.splits[split], self.cfg.image_root, self.cfg.canvas_hw, augment, self.cfg.input_mode)
        return DataLoader(
            dataset,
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

    def _batches_per_epoch(self) -> int:
        batches = len(self.train_loader)
        return min(batches, self.cfg.max_steps_per_epoch) if self.cfg.max_steps_per_epoch else batches

    def _log_split_summary(self) -> None:
        summary = {
            name: {
                "images": len(df),
                "positive_images": int(df.is_positive.sum()),
                "boxes": int(df.labels.apply(len).sum()),
                "untargeted_only_images": int((df.has_untargeted & ~df.is_positive).sum()),
            }
            for name, df in self.splits.items()
        }
        (self.run_dir / "splits.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))

    def fit(self) -> None:
        start_epoch, best_score, epochs_without_improvement = self._restore_training_state()
        for epoch in range(start_epoch, self.cfg.epochs):
            start = time.time()
            train_losses = self.train_one_epoch(epoch)
            if not self._is_eval_epoch(epoch):
                self.ema.module.save_pretrained(self.models_dir / "last")
                print(f"epoch {epoch + 1}: loss={train_losses['loss']:.4f} ({(time.time() - start) / 60:.1f} min, no validation)")
                self._save_training_state(epoch + 1, best_score, epochs_without_improvement)
                continue
            val_metrics, _, _ = self.evaluate(self.ema.module, self.val_loader)
            score = val_metrics[self.cfg.select_metric]
            self._log_epoch(epoch, train_losses, val_metrics, time.time() - start)

            self.ema.module.save_pretrained(self.models_dir / "last")
            if score > best_score:
                best_score, epochs_without_improvement = score, 0
                self.ema.module.save_pretrained(self.models_dir / "best")
                print(f"new best {self.cfg.select_metric}={score:.4f} at epoch {epoch + 1}")
            else:
                epochs_without_improvement += 1
                if self.cfg.early_stop_patience and epochs_without_improvement >= self.cfg.early_stop_patience:
                    print(f"early stopping at epoch {epoch + 1}")
                    self._save_training_state(self.cfg.epochs, best_score, epochs_without_improvement)
                    break
            self._save_training_state(epoch + 1, best_score, epochs_without_improvement)

    def _stateful_parts(self) -> dict:
        return {"model": self.model, "ema": self.ema.module, "optimizer": self.optimizer, "scheduler": self.scheduler}

    def _save_training_state(self, next_epoch: int, best_score: float, epochs_without_improvement: int) -> None:
        state = {
            "next_epoch": next_epoch, "best_score": best_score, "epochs_without_improvement": epochs_without_improvement,
            "ema_updates": self.ema.updates, "parts": {name: part.state_dict() for name, part in self._stateful_parts().items()},
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all()},
        }
        target = self.models_dir / RESUME_FILE
        partial = target.with_suffix(".partial")
        torch.save(state, partial)
        os.replace(partial, target)

    def _restore_training_state(self) -> tuple[int, float, int]:
        target = self.models_dir / RESUME_FILE
        if not self.cfg.resume or not target.exists():
            return 0, -math.inf, 0
        state = torch.load(target, map_location="cpu", weights_only=False)
        for name, part in self._stateful_parts().items():
            part.load_state_dict(state["parts"][name])
        self.ema.updates = state["ema_updates"]
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        print(f"resumed from {target}: {state['next_epoch']} of {self.cfg.epochs} epochs already done")
        return state["next_epoch"], state["best_score"], state["epochs_without_improvement"]

    def _is_eval_epoch(self, epoch: int) -> bool:
        return (epoch + 1) % self.cfg.eval_every == 0 or epoch + 1 == self.cfg.epochs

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
            with torch.autocast("cuda", dtype=self.amp_dtype):
                outputs = self.model(pixel_values=self.normalize(images.to(self.device, non_blocking=True)), labels=labels)
            if not torch.isfinite(outputs.loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch + 1} batch {batch_idx}: {outputs.loss_dict}")
            (outputs.loss / self.cfg.grad_accum_steps).backward()

            if (batch_idx + 1) % self.cfg.grad_accum_steps == 0 or batch_idx + 1 == num_batches:
                self._optimizer_step()

            losses = {"loss": outputs.loss.item(), **{k: v.item() for k, v in outputs.loss_dict.items()}}
            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + value
            progress.set_postfix(loss=f"{losses['loss']:.3f}", lr=f"{self.scheduler.get_last_lr()[0]:.2e}")
        return {key: value / num_batches for key, value in totals.items()}

    def _optimizer_step(self) -> None:
        if self.cfg.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)
        self.scheduler.step()
        self.ema.update(self.model)

    @torch.no_grad()
    def evaluate(self, model: torch.nn.Module, loader: DataLoader) -> tuple[dict[str, float], list[dict], list[dict]]:
        model.eval()
        predictions, ground_truths = [], []
        for images, targets in tqdm(loader, desc="eval", leave=False):
            pixel_values = self.normalize(images.to(self.device, non_blocking=True))
            with torch.autocast("cuda", dtype=self.amp_dtype):
                if hasattr(model, "predict"):
                    batch_preds = model.predict(pixel_values)
                else:
                    outputs = model(pixel_values=pixel_values)
                    batch_preds = postprocess(
                        outputs.logits, outputs.pred_boxes, self.cfg.canvas_hw, self.cfg.max_detections, self.cfg.nms_iou
                    )
            batch_preds = [class_agnostic_nms(p, self.cfg.agnostic_nms_iou) for p in batch_preds]
            predictions += [dict(t, **p) for t, p in zip(targets, batch_preds)]
            ground_truths += [{"boxes": t["boxes"], "labels": t["labels"]} for t in targets]
        metrics = compute_metrics(predictions, ground_truths, self.cfg.class_names, self.cfg.froc_iou)
        agnostic_preds = [class_agnostic_nms(p, 0.3) for p in predictions]
        agnostic = froc_recalls(agnostic_preds, [g["boxes"] for g in ground_truths], self.cfg.froc_iou)
        metrics["agnostic/froc@0.5"] = agnostic[0.5]
        metrics["agnostic/froc@1.0"] = agnostic[1.0]
        return metrics, predictions, ground_truths

    def _log_epoch(self, epoch: int, losses: dict, metrics: dict, seconds: float) -> None:
        row = {
            "epoch": epoch + 1,
            "seconds": round(seconds, 1),
            "lr": max(self.scheduler.get_last_lr()),
            **{f"train/{k}": v for k, v in losses.items()},
            **{f"val/{k}": v for k, v in metrics.items()},
        }
        history_path = self.metrics_dir / "history.csv"
        pd.DataFrame([row]).to_csv(history_path, mode="a", header=not history_path.exists(), index=False)
        plot_training_history(
            pd.read_csv(history_path), self.cfg.class_names, self.cfg.select_metric,
            self.plots_dir / "training_history.png",
        )
        print(
            f"epoch {epoch + 1}: loss={losses['loss']:.4f} "
            f"map50={metrics['map50']:.4f} froc_mean={metrics['froc_mean']:.4f} "
            f"froc@0.5={metrics['froc@0.5']:.4f} "
            f"agn@0.5/1.0={metrics.get('agnostic/froc@0.5', float('nan')):.4f}/{metrics.get('agnostic/froc@1.0', float('nan')):.4f} "
            f"({seconds / 60:.1f} min)"
        )

    def report(self, split: str, checkpoint: str = "best") -> dict[str, float]:
        model = type(self.model).from_pretrained(self.models_dir / checkpoint).to(self.device)
        loader = self.val_loader if split == "val" else self._loader(split)
        metrics, predictions, ground_truths = self.evaluate(model, loader)
        self.split_metrics[split] = metrics

        (self.metrics_dir / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2))
        self._predictions_frame(predictions, self.splits[split]).to_csv(
            self.metrics_dir / f"{split}_predictions.csv", index=False
        )
        self._plot_split(split, loader.dataset, metrics, predictions, ground_truths)
        plot_metrics_table(self.split_metrics, self.cfg.class_names, self.plots_dir / "metrics_summary.png")
        print(f"{split}: " + json.dumps(metrics, indent=2))
        return metrics

    def _plot_split(
        self, split: str, dataset: MammoDetectionDataset, metrics: dict, predictions: list[dict], ground_truths: list[dict]
    ) -> None:
        curves = compute_curves(predictions, ground_truths, self.cfg.class_names, self.cfg.froc_iou)
        split_dir = self.plots_dir / split
        plot_froc(curves, metrics, split, self.cfg.froc_iou, split_dir / "froc.png")
        plot_precision_recall(curves, metrics, split, split_dir / "precision_recall.png")
        plot_image_roc(curves, metrics, split, split_dir / "image_roc.png")

        thresholds = {i: curves[name].score_at_fp_rate(0.5) for i, name in enumerate(self.cfg.class_names)}
        records = self.splits[split]
        chosen = self._select_examples(records)
        plot_examples(
            images=[(dataset[i][0][0].numpy() * 255).astype(np.uint8) for i in chosen],
            ground_truths=[ground_truths[i] for i in chosen],
            predictions=[predictions[i] for i in chosen],
            titles=[f"{records.laterality[i]}-{records.view_position[i]} · {records.image_id[i][:8]}" for i in chosen],
            thresholds=thresholds,
            class_names=self.cfg.class_names,
            split=split,
            path=split_dir / "examples.png",
        )

    def _select_examples(self, records: pd.DataFrame) -> list[int]:
        rng = np.random.default_rng(self.cfg.seed)
        groups = [
            np.flatnonzero(records.labels.apply(lambda labels: class_idx in labels).to_numpy())
            for class_idx in range(len(self.cfg.class_names))
        ]
        groups.append(np.flatnonzero(~records.is_positive.to_numpy()))
        chosen: list[int] = []
        for group in groups:
            candidates = np.setdiff1d(group, chosen)
            chosen += rng.choice(candidates, min(EXAMPLES_PER_GROUP, len(candidates)), replace=False).tolist()
        return chosen

    def _predictions_frame(self, predictions: list[dict], records: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for pred in predictions:
            record = records.iloc[pred["index"]]
            boxes = pred["boxes"].numpy() / pred["scale"]
            if pred["mirrored"]:
                boxes[:, [0, 2]] = pred["source_width"] - boxes[:, [2, 0]]
            for box, score, label in zip(boxes, pred["scores"].tolist(), pred["labels"].tolist()):
                rows.append(
                    {
                        "image_id": record.image_id,
                        "study_id": record.study_id,
                        "label": self.cfg.class_names[label],
                        "score": score,
                        "crp_xmin": box[0],
                        "crp_ymin": box[1],
                        "crp_xmax": box[2],
                        "crp_ymax": box[3],
                    }
                )
        return pd.DataFrame(rows)
