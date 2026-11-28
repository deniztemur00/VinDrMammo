"""BI-RADS 4-view ConvNeXt training — full 5000-study run.

Plain loop (no trainer class): focal loss + effective-number class weights for
imbalance, cosine-annealing LR with linear warmup (timm CosineLRScheduler),
StratifiedGroupKFold split on per-study most-severe BI-RADS. Validation reports
AUC-ROC, confusion matrix and classification report for BI-RADS (plotting lifted
from train_multitask_gem.py). All knobs in TrainConfig.

Run (inside tmux): python train_multitask.py
"""

import csv
import json
import os
from dataclasses import asdict, dataclass
from itertools import cycle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.special import softmax
from sklearn.metrics import (
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

from convnext import ConvNeXtConfig, MultiViewConvNeXt
from vit import MultiViewViT, MultiViewViTConfig
from dataset_gem import MammoDataset


@dataclass
class TrainConfig:
    # Results root. The actual run folder is results_root/run_name (auto-built
    # from the settings below unless run_name is set explicitly).
    results_root: str = "/home/deniztemur/Results/Classification/forbidden_zones"
    run_name: str = ""           # blank -> auto (e.g. "vit_768_2view_full_dataset")
    dataset_tag: str = "full_dataset"  # scope label for the run folder name
    name: str = "birads"         # filename prefix inside the run folder
    backbone: str = "convnext"  # "convnext" | "vit"
    num_views: int = 2
    img_size: int = 768
    epochs: int = 40
    batch_size: int = 4          # physical batch (breasts). Small at high res.
    grad_accum_steps: int = 8    # effective batch = batch_size * grad_accum_steps
    lr: float = 1e-4
    weight_decay: float = 0.05
    warmup_epochs: int = 3
    warmup_lr: float = 1e-6
    min_lr: float = 1e-6
    label_smoothing: float = 0.1
    # Plain CE + gentle sqrt-inverse-freq weights. The focal + effective-number
    # (20x spread) recipe drove the epoch-to-epoch class flipping (diagnose_v2,
    # claude_logs.txt 2026-07-17 session 4); sqrt-inv-freq is far gentler.
    use_amp: bool = True
    num_workers: int = 8
    seed: int = 1337
    nlm_h: int = 0  # NLM denoise strength (both splits). 0=off; 3 = gentle,
                    # edge-preserving (h=7 plasticizes fine detail — session 6).
    # tqdm refresh throttle (seconds). When stdout is redirected to a file
    # (non-TTY), tqdm emits a newline per refresh instead of overwriting in
    # place, so batch-level updates flood the log. A large interval collapses
    # each epoch's bar to a few lines.
    tqdm_min_interval: float = 30.0

    @property
    def out_dir(self) -> str:
        """results_root/<run_name>, where run_name auto-encodes the key settings,
        e.g. vit_768_2view_full_dataset."""
        name = self.run_name or (
            f"{self.backbone}_{self.img_size}_{self.num_views}view_{self.dataset_tag}"
        )
        return os.path.join(self.results_root, name)


class FocalLoss(nn.Module):
    """Focal loss with optional per-class weight and label smoothing.

    Kept for the diagnostic scripts that import it; the trainer no longer uses it
    (see the loss note in TrainConfig / claude_logs.txt 2026-07-17 session 4).
    """

    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.register_buffer("weight", weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits, targets, weight=self.weight,
            label_smoothing=self.label_smoothing, reduction="none",
        )
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        return ((1.0 - pt) ** self.gamma * ce).mean()


def effective_number_weights(counts: np.ndarray, beta: float) -> torch.Tensor:
    """Class weights via effective number of samples (Cui et al. 2019).

    Kept for diagnostic imports; the trainer uses sqrt_inverse_freq_weights now.
    """
    counts = np.maximum(counts, 1)
    eff = (1.0 - np.power(beta, counts)) / (1.0 - beta)
    w = (1.0 / eff)
    w = w / w.sum() * len(counts)  # normalize so mean weight ~1
    return torch.tensor(w, dtype=torch.float32)


def sqrt_inverse_freq_weights(counts: np.ndarray) -> torch.Tensor:
    """Gentle class weights: 1/sqrt(freq), mean-normalized to ~1.

    Far smaller spread than effective-number weights (which reached ~20x here and
    drove the rare-class seesaw). sqrt tempers the imbalance without letting a
    single rare sample dominate a batch's gradient."""
    counts = np.maximum(counts, 1)
    w = 1.0 / np.sqrt(counts)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


def build_model(cfg, num_classes):
    """Instantiate the backbone selected in cfg.backbone."""
    if cfg.backbone == "vit":
        return MultiViewViT(
            MultiViewViTConfig(num_birads_classes=num_classes,
                               image_size=cfg.img_size)
        )
    return MultiViewConvNeXt(
        ConvNeXtConfig(num_birads_classes=num_classes, image_size=cfg.img_size)
    )


def plot_confusion_matrix(targets, preds, labels, path, title):
    cm = confusion_matrix(targets, preds, labels=range(len(labels)))
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _per_class_auc(targets, probs, num_classes):
    """One-vs-rest AUC per class. NaN for a class absent from val (undefined),
    so macro AUC via nanmean skips it instead of dragging the mean to 0."""
    y_bin = label_binarize(targets, classes=range(num_classes))
    aucs = np.full(num_classes, np.nan)
    for i in range(num_classes):
        if 0 < y_bin[:, i].sum() < len(targets):  # need both pos and neg present
            fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
            aucs[i] = auc(fpr, tpr)
    return aucs


def plot_roc(targets, probs, labels, path, title):
    """Per-class + micro/macro ROC. Returns macro AUC. Lifted from gem trainer."""
    n = len(labels)
    y_bin = label_binarize(targets, classes=range(n))
    if y_bin.shape[1] != n or not np.isfinite(probs).all():
        print(f"Skipping ROC ({title}): class mismatch or non-finite scores.")
        return None

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n):
        if y_bin[:, i].sum() > 0:
            fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], probs[:, i])
            roc_auc[i] = auc(fpr[i], tpr[i])
        else:
            fpr[i], tpr[i], roc_auc[i] = np.array([0, 1]), np.array([0, 1]), 0.0

    fpr["micro"], tpr["micro"], _ = roc_curve(y_bin.ravel(), probs.ravel())
    roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n):
        if y_bin[:, i].sum() > 0:
            mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n
    roc_auc["macro"] = auc(all_fpr, mean_tpr)

    plt.figure(figsize=(9, 7))
    plt.plot(fpr["micro"], tpr["micro"], ":", lw=4, color="deeppink",
             label=f"micro (AUC={roc_auc['micro']:.3f})")
    plt.plot(all_fpr, mean_tpr, ":", lw=4, color="navy",
             label=f"macro (AUC={roc_auc['macro']:.3f})")
    colors = cycle(["aqua", "darkorange", "cornflowerblue", "green", "red"])
    for i, color in zip(range(n), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f"{labels[i]} (AUC={roc_auc[i]:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=2)
    plt.xlim([0, 1]); plt.ylim([0, 1.05])
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(title); plt.legend(loc="lower right"); plt.grid(True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
    return roc_auc["macro"]


@torch.no_grad()
def validate(model, loader, device, loss_fn, min_interval=30.0, use_amp=True):
    model.eval()
    all_logits, all_targets = [], []
    val_loss = 0.0
    for images, labels in tqdm(loader, desc="Validate", leave=False,
                               mininterval=min_interval, dynamic_ncols=True):
        images = images.to(device)
        labels = labels.to(device)
        with torch.cuda.amp.autocast(enabled=use_amp and device == "cuda"):
            logits = model(images)
        logits = logits.float()
        val_loss += loss_fn(logits, labels).item()
        all_logits.append(logits.cpu().numpy())
        all_targets.append(labels.cpu().numpy())
    logits = np.concatenate(all_logits)
    targets = np.concatenate(all_targets)
    preds = logits.argmax(axis=1)
    return val_loss / len(loader), logits, targets, preds


def run_training(train_df, val_df, birads_map, cfg: TrainConfig):
    """Train + validate the BI-RADS ConvNeXt on prebuilt splits.

    run.py owns data loading/splitting and calls this. The shared birads_map
    (built over the full df) must be injected into both splits so a split
    missing a rare class can't shift label indices.
    """
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    os.makedirs(cfg.out_dir, exist_ok=True)
    print(f"Output dir: {cfg.out_dir}")

    # Full run settings, so any result folder is self-describing.
    cfg_dump = {k: v for k, v in asdict(cfg).items()}
    cfg_dump["out_dir"] = cfg.out_dir
    with open(os.path.join(cfg.out_dir, "run_config.json"), "w") as fh:
        json.dump(cfg_dump, fh, indent=2)

    num_classes = len(birads_map)
    birads_labels = list(birads_map.keys())
    print(f"Train studies: {train_df['study_id'].nunique()} | "
          f"Val studies: {val_df['study_id'].nunique()}")

    train_ds = MammoDataset(train_df, split="train", img_size=cfg.img_size,
                            birads_map=birads_map, nlm_h=cfg.nlm_h)
    val_ds = MammoDataset(val_df, split="test", img_size=cfg.img_size,
                          birads_map=birads_map, nlm_h=cfg.nlm_h)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=True,
                              drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, num_classes).to(device)
    print(f"Backbone: {cfg.backbone} | "
          f"Params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | {device}")

    counts = train_ds.compute_label_distribution()
    class_weights = sqrt_inverse_freq_weights(counts).to(device)
    print(f"Class counts: {counts.tolist()} | "
          f"weights: {[round(w, 3) for w in class_weights.tolist()]}")

    loss_fn = nn.CrossEntropyLoss(weight=class_weights,
                                  label_smoothing=cfg.label_smoothing).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.use_amp and device == "cuda")
    # LR schedule steps once per OPTIMIZER update (per accumulation window),
    # not per micro-batch.
    steps_per_epoch = len(train_loader) // cfg.grad_accum_steps
    scheduler = CosineLRScheduler(
        optimizer,
        t_initial=cfg.epochs * steps_per_epoch,
        lr_min=cfg.min_lr,
        warmup_t=cfg.warmup_epochs * steps_per_epoch,
        warmup_lr_init=cfg.warmup_lr,
    )

    # Per-epoch validation history. Written incrementally so a killed run still
    # leaves a readable log. Per-class recall/AUC columns added per BI-RADS class.
    metrics_path = os.path.join(cfg.out_dir, f"{cfg.name}_metrics.csv")
    csv_fields = (
        ["epoch", "train_loss", "val_loss", "acc", "macro_precision",
         "macro_recall", "macro_f1", "macro_auc"]
        + [f"recall_{l}" for l in birads_labels]
        + [f"auc_{l}" for l in birads_labels]
    )
    metrics_fh = open(metrics_path, "w", newline="")
    metrics_writer = csv.DictWriter(metrics_fh, fieldnames=csv_fields)
    metrics_writer.writeheader()

    best_f1 = -1.0
    for epoch in range(cfg.epochs):
        model.train()
        running = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{cfg.epochs}",
                    mininterval=cfg.tqdm_min_interval, dynamic_ncols=True)
        optimizer.zero_grad()
        n_updates = 0
        for step, (images, labels) in enumerate(pbar):
            images = images.to(device)
            labels = labels.to(device)

            with torch.cuda.amp.autocast(enabled=cfg.use_amp and device == "cuda"):
                loss = loss_fn(model(images), labels) / cfg.grad_accum_steps
            scaler.scale(loss).backward()

            if (step + 1) % cfg.grad_accum_steps == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step(epoch * steps_per_epoch + n_updates)
                n_updates += 1

            running += loss.item() * cfg.grad_accum_steps
            pbar.set_postfix({"loss": f"{loss.item() * cfg.grad_accum_steps:.4f}",
                              "lr": f"{optimizer.param_groups[0]['lr']:.2e}"})

        train_loss = running / len(train_loader)
        val_loss, logits, targets, preds = validate(
            model, val_loader, device, loss_fn, cfg.tqdm_min_interval, cfg.use_amp)

        f1 = f1_score(targets, preds, average="macro", zero_division=0)
        prec = precision_score(targets, preds, average="macro", zero_division=0)
        rec = recall_score(targets, preds, average="macro", zero_division=0)
        acc = float((preds == targets).mean())
        probs = softmax(logits, axis=1)

        per_class_recall = recall_score(
            targets, preds, labels=list(range(num_classes)),
            average=None, zero_division=0)
        per_class_auc = _per_class_auc(targets, probs, num_classes)
        macro_auc = float(np.nanmean(per_class_auc))

        # Always keep the LATEST epoch's plots; the BEST epoch's are copied to
        # _best_* below so both survive independently.
        plot_roc(targets, probs, birads_labels,
                 os.path.join(cfg.out_dir, f"{cfg.name}_last_roc.png"), "BI-RADS ROC")
        plot_confusion_matrix(
            targets, preds, birads_labels,
            os.path.join(cfg.out_dir, f"{cfg.name}_last_cm.png"),
            "BI-RADS Confusion Matrix")

        print(f"Epoch {epoch + 1}/{cfg.epochs}  train_loss={train_loss:.4f}  "
              f"val_loss={val_loss:.4f}  acc={acc:.3f}  P={prec:.3f} R={rec:.3f} "
              f"F1={f1:.3f}  macroAUC={macro_auc:.3f}")
        print("  per-class recall: " + "  ".join(
            f"{l}={r:.3f}" for l, r in zip(birads_labels, per_class_recall)))
        print("  per-class AUC:    " + "  ".join(
            f"{l}={a:.3f}" for l, a in zip(birads_labels, per_class_auc)))
        report_txt = classification_report(
            targets, preds, labels=list(range(num_classes)),
            target_names=birads_labels, digits=4, zero_division=0)
        print(report_txt)

        row = {"epoch": epoch + 1, "train_loss": round(train_loss, 5),
               "val_loss": round(val_loss, 5), "acc": round(acc, 5),
               "macro_precision": round(prec, 5), "macro_recall": round(rec, 5),
               "macro_f1": round(f1, 5), "macro_auc": round(macro_auc, 5)}
        for l, r in zip(birads_labels, per_class_recall):
            row[f"recall_{l}"] = round(float(r), 5)
        for l, a in zip(birads_labels, per_class_auc):
            row[f"auc_{l}"] = round(float(a), 5)
        metrics_writer.writerow(row)
        metrics_fh.flush()

        # Last-epoch checkpoint every epoch (survives a crash / lets you resume).
        torch.save(model.state_dict(),
                   os.path.join(cfg.out_dir, f"{cfg.name}_last.pt"))

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(),
                       os.path.join(cfg.out_dir, f"{cfg.name}_best.pt"))
            # Best-epoch plots + report, kept separate from the _last_* ones.
            plot_roc(targets, probs, birads_labels,
                     os.path.join(cfg.out_dir, f"{cfg.name}_best_roc.png"),
                     f"BI-RADS ROC (best, epoch {epoch + 1})")
            plot_confusion_matrix(
                targets, preds, birads_labels,
                os.path.join(cfg.out_dir, f"{cfg.name}_best_cm.png"),
                f"BI-RADS Confusion Matrix (best, epoch {epoch + 1})")
            with open(os.path.join(cfg.out_dir, f"{cfg.name}_best_report.txt"), "w") as fh:
                fh.write(f"Epoch {epoch + 1}  macroF1={f1:.4f}  "
                         f"macroAUC={macro_auc:.4f}  acc={acc:.4f}\n")
                fh.write("per-class recall: " + "  ".join(
                    f"{l}={r:.4f}" for l, r in zip(birads_labels, per_class_recall)) + "\n")
                fh.write("per-class AUC:    " + "  ".join(
                    f"{l}={a:.4f}" for l, a in zip(birads_labels, per_class_auc)) + "\n\n")
                fh.write(report_txt)
            print(f"  -> saved best (F1={best_f1:.3f})")

    metrics_fh.close()
    return best_f1
