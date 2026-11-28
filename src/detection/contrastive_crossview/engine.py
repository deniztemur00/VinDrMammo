import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.detection.contrastive_crossview.config import ContrastiveConfig
from src.detection.contrastive_crossview.crops import crop_window
from src.detection.contrastive_crossview.data import ROLES, CropBatch, CrossViewCropDataset, PairBatchSampler, collate_items
from src.detection.contrastive_crossview.losses import pair_statistics, sigmoid_pair_loss
from src.detection.contrastive_crossview.model import CrossViewEncoder
from src.detection.contrastive_crossview.tables import (
    any_finding_boxes, lesion_table, load_candidates, negative_pools, normal_breasts, positive_pairs, training_records,
)
from src.detection.engine import seed_worker
from src.detection.model import warmup_cosine

RESUME_FILE = "resume.pt"
VAL_ITEMS_PER_BATCH = 4


def split_inner_validation(studies: pd.Series, fraction: float, seed: int) -> set[str]:
    unique = np.sort(studies.unique())
    rng = np.random.default_rng(seed)
    return set(rng.choice(unique, max(1, round(fraction * len(unique))), replace=False))


def lesion_window_mm(pairs: pd.DataFrame, images: pd.DataFrame, cfg: ContrastiveConfig) -> np.ndarray:
    spacing = images.set_index("image_id").mm_per_px
    sides = [crop_window(box, spacing[image], cfg.crop_context, cfg.min_crop_mm)[2] * spacing[image]
             for column, image_column in (("cc_box", "image_id_cc"), ("mlo_box", "image_id_mlo"))
             for box, image in zip(pairs[column], pairs[image_column])]
    return np.asarray(sides, np.float32)


class ContrastiveTrainer:
    def __init__(self, cfg: ContrastiveConfig) -> None:
        self.cfg = cfg
        self.device = torch.device("cuda")
        self.amp_dtype = getattr(torch, cfg.amp_dtype)
        self.models_dir = cfg.run_dir / "models"
        self.models_dir.mkdir(parents=True, exist_ok=True)
        cfg.save(cfg.run_dir / "config.json")

        images = training_records(cfg)
        candidates = load_candidates(cfg, images)
        pairs = positive_pairs(lesion_table(images))
        normals = normal_breasts(images)
        pairs, normals = pairs[pairs.fold != cfg.fold], normals[normals.fold != cfg.fold]
        if cfg.limit_pairs:
            pairs = pairs.sample(cfg.limit_pairs, random_state=cfg.seed)
        inner_val = split_inner_validation(pd.concat([pairs.study_id, normals.study_id]), cfg.inner_val_fraction, cfg.seed)
        self.train_pairs, self.val_pairs = pairs[~pairs.study_id.isin(inner_val)], pairs[pairs.study_id.isin(inner_val)]
        train_normals, val_normals = normals[~normals.study_id.isin(inner_val)], normals[normals.study_id.isin(inner_val)]
        val_normals = val_normals.sample(min(cfg.val_normal_breasts, len(val_normals)), random_state=cfg.seed)
        negatives = negative_pools(candidates, any_finding_boxes(cfg), cfg.hard_pool)
        window_mm = lesion_window_mm(self.train_pairs, images, cfg)
        self.train_set = CrossViewCropDataset(cfg, self.train_pairs, train_normals, images, negatives, window_mm, train=True)
        self.val_set = CrossViewCropDataset(cfg, self.val_pairs, val_normals, images, negatives, window_mm, train=False)
        print(f"fold {cfg.fold} held out | train pairs {len(self.train_pairs)}, normal breasts {len(train_normals)} | "
              f"inner validation pairs {len(self.val_pairs)}, normal breasts {len(val_normals)}", flush=True)

        self.model = CrossViewEncoder(cfg, pretrained=True).to(self.device)
        self.optimizer = torch.optim.AdamW(self._param_groups(), lr=cfg.head_lr)
        self.steps_per_epoch = -(-len(self.train_pairs) // cfg.pairs_per_batch)
        schedule = warmup_cosine(cfg.epochs * self.steps_per_epoch, cfg.warmup_steps, cfg.min_lr_ratio)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedule)

    def _param_groups(self) -> list[dict]:
        cfg = self.cfg
        backbone = [p for p in self.model.backbone.parameters() if p.requires_grad]
        heads = list(self.model.heads.parameters())
        decay = lambda params: [p for p in params if p.ndim > 1]
        no_decay = lambda params: [p for p in params if p.ndim <= 1]
        return [
            {"params": decay(backbone), "lr": cfg.backbone_lr, "weight_decay": cfg.weight_decay},
            {"params": no_decay(backbone), "lr": cfg.backbone_lr, "weight_decay": 0.0},
            {"params": decay(heads), "lr": cfg.head_lr, "weight_decay": cfg.weight_decay},
            {"params": [*no_decay(heads), self.model.log_scale, self.model.bias], "lr": cfg.head_lr, "weight_decay": 0.0},
        ]

    def _train_loader(self, epoch: int) -> DataLoader:
        cfg = self.cfg
        sampler = PairBatchSampler(len(self.train_pairs), len(self.train_set) - len(self.train_pairs),
                                   cfg.pairs_per_batch, cfg.normals_per_batch, cfg.seed + epoch)
        return DataLoader(self.train_set, batch_sampler=sampler, num_workers=cfg.num_workers, collate_fn=collate_items,
                          pin_memory=True, worker_init_fn=seed_worker, generator=torch.Generator().manual_seed(cfg.seed + epoch))

    def fit(self) -> None:
        start_epoch, best = self._restore()
        for epoch in range(start_epoch, self.cfg.epochs):
            start = time.time()
            train = self.train_one_epoch(epoch)
            val = self.validate()
            row = {"epoch": epoch + 1, "minutes": round((time.time() - start) / 60, 2), "lr_head": self.scheduler.get_last_lr()[2],
                   **{f"train/{k}": v for k, v in train.items()}, **val}
            self._log(row)
            torch.save(self.model.state_dict(), self.models_dir / "last.pt")
            if val[self.cfg.select_metric] > best:
                best = val[self.cfg.select_metric]
                torch.save(self.model.state_dict(), self.models_dir / "best.pt")
                print(f"  new best {self.cfg.select_metric}={best:.4f}", flush=True)
            self._save_resume(epoch + 1, best)

    def train_one_epoch(self, epoch: int) -> dict[str, float]:
        self.model.train()
        totals: dict[str, float] = {}
        steps = 0
        for batch in self._train_loader(epoch):
            logits, cc_keys, mlo_keys = self._pair_logits(batch)
            loss = sigmoid_pair_loss(logits, cc_keys, mlo_keys)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch + 1} step {steps}")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            self.scheduler.step()
            stats = {"loss": loss.item(), "logit_scale": self.model.log_scale.exp().item(), "logit_bias": self.model.bias.item(),
                     **pair_statistics(logits, cc_keys, mlo_keys)}
            for key, value in stats.items():
                totals[key] = totals.get(key, 0.0) + value
            steps += 1
        return {key: value / steps for key, value in totals.items()}

    def _pair_logits(self, batch: CropBatch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        views = batch.views.to(self.device)
        with torch.autocast("cuda", dtype=self.amp_dtype):
            embeddings = self.model.embed(batch.crops.to(self.device, non_blocking=True), views)
        cc, mlo = views == 0, views == 1
        keys = batch.pair_keys.to(self.device)
        return self.model.pair_logits(embeddings[cc], embeddings[mlo]), keys[cc], keys[mlo]

    @torch.no_grad()
    def embed_dataset(self, dataset: CrossViewCropDataset) -> pd.DataFrame:
        self.model.eval()
        loader = DataLoader(dataset, batch_size=VAL_ITEMS_PER_BATCH, num_workers=self.cfg.num_workers, collate_fn=collate_items)
        parts = []
        for batch in loader:
            with torch.autocast("cuda", dtype=self.amp_dtype):
                embeddings = self.model.embed(batch.crops.to(self.device), batch.views.to(self.device)).float().cpu()
            parts.append(pd.DataFrame({"view": batch.views.numpy(), "pair_key": batch.pair_keys.numpy(),
                                       "role": np.array(ROLES)[batch.roles.numpy()], "item": batch.items.numpy(),
                                       "embedding": list(embeddings.numpy())}))
        return pd.concat(parts, ignore_index=True)

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        table = self.embed_dataset(self.val_set)
        cc, mlo = table[table.view == 0].reset_index(drop=True), table[table.view == 1].reset_index(drop=True)
        z_cc, z_mlo = (torch.from_numpy(np.stack(t.embedding.to_numpy())).to(self.device) for t in (cc, mlo))
        logits = self.model.pair_logits(z_cc, z_mlo)
        cc_keys, mlo_keys = (torch.from_numpy(t.pair_key.to_numpy()).to(self.device) for t in (cc, mlo))
        loss = sigmoid_pair_loss(logits, cc_keys, mlo_keys).item()
        scores = logits.float().cpu().numpy()
        positive = scores[np.ix_(cc.index[cc.role == "lesion"], mlo.index[mlo.role == "lesion"])]
        same_lesion = np.equal.outer(cc.pair_key[cc.role == "lesion"].to_numpy(), mlo.pair_key[mlo.role == "lesion"].to_numpy())
        true_pairs, other_lesions = positive[same_lesion], positive[~same_lesion]
        same_breast = np.equal.outer(cc.item.to_numpy(), mlo.item.to_numpy())
        both_lesions = np.logical_and.outer((cc.role == "lesion").to_numpy(), (mlo.role == "lesion").to_numpy())
        false_alarm_pairs = scores[same_breast & ~both_lesions]
        auc = lambda pos, neg: roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg])
        return {"val/loss": loss, "val/identity_auc": auc(true_pairs, other_lesions), "val/pair_auc": auc(true_pairs, false_alarm_pairs),
                "val/true_pairs": len(true_pairs), "val/false_alarm_pairs": len(false_alarm_pairs)}

    def _log(self, row: dict) -> None:
        path = self.cfg.run_dir / "history.csv"
        pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)
        print(f"epoch {row['epoch']}: loss {row['train/loss']:.4f} (pos p {row['train/positive_probability']:.3f}, "
              f"neg p {row['train/negative_probability']:.4f}, scale {row['train/logit_scale']:.1f}) | val loss {row['val/loss']:.4f}, "
              f"identity AUC {row['val/identity_auc']:.3f}, pair AUC {row['val/pair_auc']:.3f} ({row['minutes']} min)", flush=True)

    def _save_resume(self, next_epoch: int, best: float) -> None:
        state = {"next_epoch": next_epoch, "best": best, "model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(),
                 "scheduler": self.scheduler.state_dict(),
                 "rng": {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
                         "cuda": torch.cuda.get_rng_state_all()}}
        partial = self.models_dir / f"{RESUME_FILE}.partial"
        torch.save(state, partial)
        os.replace(partial, self.models_dir / RESUME_FILE)

    def _restore(self) -> tuple[int, float]:
        path = self.models_dir / RESUME_FILE
        if not self.cfg.resume or not path.exists():
            return 0, -math.inf
        state = torch.load(path, map_location="cpu", weights_only=False)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["rng"]["python"])
        np.random.set_state(state["rng"]["numpy"])
        torch.set_rng_state(state["rng"]["torch"])
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        print(f"resumed from {path}: {state['next_epoch']} of {self.cfg.epochs} epochs done", flush=True)
        return state["next_epoch"], state["best"]
