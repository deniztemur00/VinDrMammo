import os
import copy
import torch
import torch.nn.functional as F
from tqdm import tqdm
from dataclasses import dataclass
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
    precision_score,
    roc_curve,
    auc,
)
from sklearn.preprocessing import label_binarize
import seaborn as sns
import numpy as np
from itertools import cycle
from scipy.special import softmax
from torch.amp import GradScaler, autocast
from typing import Optional
from torch import nn


@dataclass
class TrainerConfig:
    epochs: int = 10
    lr: float = 1e-4
    weight_decay: float = 0.05
    model_dir: str = "models/"
    plot_dir: str = "plots/"
    name: Optional[str] = None
    focal_loss_gamma: float = 2.0
    label_smoothing: float = 0.1
    early_stopping_patience: int = 10
    birads_loss_weight: float = 1.5
    density_loss_weight: float = 1.0
    findings_loss_weight: float = 2.0
    birads_class_weights: Optional[torch.Tensor] = None
    density_class_weights: Optional[torch.Tensor] = None
    findings_class_weights: Optional[torch.Tensor] = None
    # When True, missing class_weights tensors are auto-computed from the train
    # dataset distribution using "effective number of samples" (Cui et al. 2019),
    # which is gentler than raw inverse-frequency on tail classes and keeps the
    # rare-but-severe findings (Mass, Suspicious Calcification, …) from being
    # drowned out by "No Finding".
    auto_class_weights: bool = True
    class_weight_beta: float = 0.9999
    # --- SOTA training recipe knobs ---
    # Layer-wise LR decay for ViT backbone (DeiT / BEiT recipe). Backbone is split
    # into N stages and each lower stage gets lr * (llrd_decay ** depth_from_top).
    # 0.65 is the BEiT default; 0.75 is gentler for shallower fine-tuning.
    llrd_decay: float = 0.75
    backbone_lr_scale: float = 0.1  # head_lr * scale = top-of-backbone lr
    # OneCycle warmup fraction — longer warmup helps ViT-MoE stability
    warmup_pct: float = 0.1
    # EMA of the model weights (Polyak averaging) — improves val stability,
    # especially with a noisy router. 0.0 disables.
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    # Tasks whose macro-F1 is averaged into the checkpoint/early-stopping metric.
    # Defaults to all three; set e.g. ("birads", "density") to exclude an
    # untrained head from selection when its loss weight is 0.
    selection_tasks: tuple = ("birads", "density", "findings")


class FocalLoss(nn.Module):
    """Focal loss with optional class weights and label smoothing.

    Combining focal (down-weights easy examples) with label smoothing
    (caps confident-but-wrong updates) is a standard recipe for noisy
    medical labels — see e.g. "Combined Focal Label Smoothing Loss" in the
    recent VinDr-Mammo density work (Yilmaz et al. 2024).
    """

    def __init__(self, gamma=2.0, reduction="mean", weight=None, label_smoothing=0.0):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.weight = weight
        self.label_smoothing = label_smoothing

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(
            inputs,
            targets,
            reduction="none",
            weight=self.weight,
            label_smoothing=self.label_smoothing,
        )
        pt = torch.exp(-ce_loss)
        focal_term = (1 - pt) ** self.gamma * ce_loss

        if self.reduction == "mean":
            return focal_term.mean()
        if self.reduction == "sum":
            return focal_term.sum()
        return focal_term


class ModelEMA:
    """Polyak / exponential moving average of model weights.

    Maintains a shadow copy that is updated after each optimiser step. Validation
    is run against the shadow copy, which is typically smoother (and a fraction
    of a point better) than the live weights — especially when the loss is noisy
    (MoE routing, focal+smoothing, small batch).
    """

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            src = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(src.detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(src)


def _build_llrd_param_groups(
    model: nn.Module,
    head_lr: float,
    backbone_lr: float,
    decay: float,
    weight_decay: float,
):
    """Build optimiser param groups with layer-wise LR decay for the ViT backbone.

    Standard ViT fine-tuning recipe (BEiT/DeiT-III): the top backbone block uses
    `backbone_lr`, and each lower block scales by `decay` per depth step. Patch
    embed / pos embed get the smallest LR. Non-backbone params (MoE, heads,
    fusion transformer) all use `head_lr`. Bias and norm params are kept
    weight-decay-free, which is the modern default.
    """
    backbone = getattr(model, "backbone", getattr(model, "cnn", None))
    backbone_param_ids = set()
    groups = []

    def _no_wd(name: str, param: torch.Tensor) -> bool:
        return param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()

    if backbone is not None:
        # Discover transformer block count for LLRD depth indexing
        blocks = getattr(backbone, "blocks", None)
        num_blocks = len(blocks) if blocks is not None else 0
        # Total "depth bins" = blocks + 1 (embeddings) so embed gets the smallest LR
        num_layers = num_blocks + 1

        def _layer_id(param_name: str) -> int:
            # 0 = patch / pos / cls embed (deepest, smallest LR)
            if any(
                tag in param_name
                for tag in ("patch_embed", "pos_embed", "cls_token", "stem")
            ):
                return 0
            if param_name.startswith("blocks."):
                try:
                    return 1 + int(param_name.split(".")[1])
                except (IndexError, ValueError):
                    return num_layers - 1
            # final norm / anything else attached to the backbone
            return num_layers - 1

        for name, p in backbone.named_parameters():
            if not p.requires_grad:
                continue
            backbone_param_ids.add(id(p))
            lid = _layer_id(name)
            scale = decay ** (num_layers - 1 - lid)
            groups.append(
                {
                    "params": [p],
                    "lr": backbone_lr * scale,
                    "weight_decay": 0.0 if _no_wd(name, p) else weight_decay,
                    "_group": f"backbone.layer{lid}",
                }
            )

    # Everything outside the backbone: heads, MoE, fusion transformer
    head_decay_params, head_nodecay_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in backbone_param_ids:
            continue
        (head_nodecay_params if _no_wd(name, p) else head_decay_params).append(p)
    if head_decay_params:
        groups.append(
            {
                "params": head_decay_params,
                "lr": head_lr,
                "weight_decay": weight_decay,
                "_group": "head.decay",
            }
        )
    if head_nodecay_params:
        groups.append(
            {
                "params": head_nodecay_params,
                "lr": head_lr,
                "weight_decay": 0.0,
                "_group": "head.nodecay",
            }
        )
    return groups


class ClassificationTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        config: TrainerConfig,
    ):
        self.model = model
        torch.set_float32_matmul_precision(
            "high"
        )  # # Set precision for matmul operations
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.epochs = config.epochs
        self.model_dir = config.model_dir
        self.plot_dir = config.plot_dir
        self.early_stopping_patience = config.early_stopping_patience
        self.name = config.name if config.name else "classification_model"
        self.birads_loss_weight = config.birads_loss_weight
        self.density_loss_weight = config.density_loss_weight
        self.findings_loss_weight = config.findings_loss_weight
        self.selection_tasks = tuple(config.selection_tasks)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Catch model/dataset class-count mismatches up front. Without this, a
        # too-small head turns into a "cur_target >= 0 && cur_target < n_classes"
        # CUDA assert deep inside nll_loss, which is unhelpful and corrupts the
        # CUDA context for the rest of the process.
        self._assert_head_sizes_match(model, train_loader, val_loader)

        # if hasattr(torch, "compile"):
        #    self.model = torch.compile(
        #        self.model,
        #        mode="reduce-overhead",  # Options: "reduce-overhead", "max-autotune"
        #    )
        #    print("Model compiled with torch.compile()")
        # else:
        #    print("Warning: PyTorch version <2.0 - torch.compile unavailable")

        self.model.to(self.device)
        self.grad_clip = config.grad_clip

        # Layer-wise LR decay for the ViT backbone, flat LR for heads/MoE/fusion.
        # Bias and norm parameters are kept weight-decay free (DeiT-III default).
        head_lr = config.lr
        backbone_lr = config.lr * config.backbone_lr_scale
        param_groups = _build_llrd_param_groups(
            model=self.model,
            head_lr=head_lr,
            backbone_lr=backbone_lr,
            decay=config.llrd_decay,
            weight_decay=config.weight_decay,
        )
        # AdamW handles per-group weight_decay; pass a default of 0 so the
        # group-level value wins for every param.
        self.optimizer = torch.optim.AdamW(
            param_groups, lr=head_lr, weight_decay=0.0, betas=(0.9, 0.999), eps=1e-8
        )

        # Resolve per-task class weights, auto-computing from the training
        # distribution when the user did not pass an explicit tensor.
        b_w = config.birads_class_weights
        d_w = config.density_class_weights
        f_w = config.findings_class_weights
        if config.auto_class_weights and (b_w is None or d_w is None or f_w is None):
            auto_b, auto_d, auto_f = self._effective_number_weights(
                train_loader.dataset, beta=config.class_weight_beta
            )
            if b_w is None:
                b_w = auto_b
            if d_w is None:
                d_w = auto_d
            if f_w is None:
                f_w = auto_f
            print(f"[auto class weights] birads:   {b_w.tolist()}")
            print(f"[auto class weights] density:  {d_w.tolist()}")
            print(f"[auto class weights] findings: {f_w.tolist()}")

        self.birads_loss_fn = FocalLoss(
            gamma=config.focal_loss_gamma,
            weight=b_w.to(self.device) if b_w is not None else None,
            label_smoothing=config.label_smoothing,
        )
        self.density_loss_fn = FocalLoss(
            gamma=config.focal_loss_gamma,
            weight=d_w.to(self.device) if d_w is not None else None,
            label_smoothing=config.label_smoothing,
        )
        # Findings is now single-label (most severe finding across views),
        # so we use the same focal+smoothing recipe as the other tasks.
        self.findings_loss_fn = FocalLoss(
            gamma=config.focal_loss_gamma,
            weight=f_w.to(self.device) if f_w is not None else None,
            label_smoothing=config.label_smoothing,
        )

        max_lrs = [pg["lr"] for pg in param_groups]
        self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
            self.optimizer,
            max_lr=max_lrs,
            epochs=config.epochs,
            steps_per_epoch=len(train_loader),
            pct_start=config.warmup_pct,
            div_factor=25,
            final_div_factor=1000,
            anneal_strategy="cos",
        )

        self.ema = (
            ModelEMA(self.model, decay=config.ema_decay)
            if config.ema_decay and config.ema_decay > 0
            else None
        )

        print(
            f"Number of parameters: {sum(p.numel() for p in self.model.parameters() if p.requires_grad):_}"
        )

        print(f"Device: {self.device}, Model: {self.model.__class__.__name__}")
        print(
            f"Optimizer: {self.optimizer.__class__.__name__}, Scheduler: {self.scheduler.__class__.__name__}"
        )
        print(f"Training on {len(self.train_loader.dataset)} samples")

        # History tracking
        self.train_losses = []
        self.val_losses = []
        self.birads_recall_scores = []
        self.density_recall_scores = []
        self.findings_recall_scores = []
        self.birads_precision_scores = []
        self.density_precision_scores = []
        self.findings_precision_scores = []
        self.current_epoch = 0

        # Store final validation results
        self.final_birads_preds = []
        self.final_birads_targets = []
        self.final_birads_logits = []
        self.final_density_preds = []
        self.final_density_targets = []
        self.final_density_logits = []
        self.final_findings_preds = []
        self.final_findings_targets = []
        self.final_findings_logits = []
        

        # Dynamically fetch labels from dataset maps to prevent class-count mismatches
        self.birads_labels = sorted(
            self.train_loader.dataset.birads_map, key=self.train_loader.dataset.birads_map.get
        )
        self.density_labels = sorted(
            self.train_loader.dataset.density_map, key=self.train_loader.dataset.density_map.get
        )
        # Get findings labels from the dataset's findings_map
        self.findings_labels = sorted(
            self.train_loader.dataset.findings_map,
            key=self.train_loader.dataset.findings_map.get,
        )

        # Create directories
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.plot_dir, exist_ok=True)

    @staticmethod
    def _effective_number_weights(dataset, beta: float = 0.9999):
        """Cui et al. 2019 "effective number of samples" reweighting.

        w_c = (1 - beta) / (1 - beta^{n_c}); normalised so the mean equals 1
        (preserves the loss magnitude). Empty classes get weight 1.
        """
        dist = dataset.compute_label_distribution()
        weights = {}
        for task, counts in dist.items():
            counts = np.asarray(counts, dtype=np.float64)
            eff_num = np.where(counts > 0, 1.0 - np.power(beta, counts), 1.0)
            w = (1.0 - beta) / eff_num
            w = np.where(counts > 0, w, 1.0)
            # Rescale so mean weight = 1 (keeps overall loss scale comparable
            # to the unweighted version — important when combining tasks)
            w = w * (len(w) / w.sum())
            weights[task] = torch.tensor(w, dtype=torch.float32)
        return weights["birads"], weights["density"], weights["findings"]

    @staticmethod
    def _head_out_features(head: nn.Module) -> Optional[int]:
        """Return the output feature count of a multitask head (last Linear)."""
        last_linear: Optional[nn.Linear] = None
        for module in head.modules():
            if isinstance(module, nn.Linear):
                last_linear = module
        return None if last_linear is None else last_linear.out_features

    def _assert_head_sizes_match(self, model, train_loader, val_loader):
        train_ds = train_loader.dataset
        val_ds = val_loader.dataset if val_loader is not None else None

        head_specs = {
            "birads": (
                self._head_out_features(model.birads_head),
                len(train_ds.birads_map),
            ),
            "density": (
                self._head_out_features(model.density_head),
                len(train_ds.density_map),
            ),
            "findings": (
                self._head_out_features(model.findings_head),
                int(train_ds.num_findings_classes),
            ),
        }

        mismatches = [
            (task, head_n, ds_n)
            for task, (head_n, ds_n) in head_specs.items()
            if head_n is not None and head_n != ds_n
        ]
        if mismatches:
            lines = [
                "Model head size does not match the dataset class count.",
                "Update your MoEViTConfig (or whichever classifier config you "
                "use) so the values below match what the dataset reports:",
            ]
            for task, head_n, ds_n in mismatches:
                lines.append(
                    f"  - num_{task}_classes: head outputs {head_n}, "
                    f"dataset has {ds_n}"
                )
            lines.append(
                "Tip: derive these directly from the dataset, e.g. "
                "`num_findings_classes=train_dataset.num_findings_classes`."
            )
            raise ValueError("\n".join(lines))

        # Train and val datasets must agree on the findings_map ordering,
        # otherwise the same finding could mean different indices.
        if val_ds is not None and getattr(val_ds, "findings_map", None) is not None:
            if val_ds.findings_map != train_ds.findings_map:
                missing_in_val = set(train_ds.findings_map) - set(val_ds.findings_map)
                missing_in_train = set(val_ds.findings_map) - set(train_ds.findings_map)
                raise ValueError(
                    "train/val findings_map disagree — labels would be "
                    "inconsistent across splits.\n"
                    f"  in train but not val: {sorted(missing_in_val) or 'none'}\n"
                    f"  in val but not train: {sorted(missing_in_train) or 'none'}\n"
                    "Make sure your stratified split keeps every finding "
                    "category in both splits."
                )

    def _calculate_loss(self, outputs, targets):
        """Calculates the combined weighted loss. Findings is single-label."""
        birads_logits = outputs["birads_logits"]
        density_logits = outputs["density_logits"]
        findings_logits = outputs.get("findings_logits")

        birads_target = targets["birads"]
        density_target = targets["density"]
        findings_target = targets.get("findings")

        birads_loss = self.birads_loss_fn(birads_logits, birads_target)
        density_loss = self.density_loss_fn(density_logits, density_target)
        findings_loss = (
            self.findings_loss_fn(findings_logits, findings_target.long())
            if findings_logits is not None and findings_target is not None
            else torch.tensor(0.0, device=birads_logits.device)
        )
        # MoE models return an auxiliary load-balancing loss; non-MoE models omit it
        aux_loss = outputs.get("aux_loss", torch.tensor(0.0, device=birads_logits.device))

        total_loss = (
            self.birads_loss_weight * birads_loss
            + self.density_loss_weight * density_loss
            + self.findings_loss_weight * findings_loss
            + aux_loss
        )

        return total_loss, {
            "birads_loss": birads_loss,
            "density_loss": density_loss,
            "findings_loss": findings_loss,
            "total_loss": total_loss,
        }

    def train(self):
        best_val_loss = float("inf")
        best_birads_f1 = 0.0
        early_stopping_counter = 0
        scaler = GradScaler(
            "cuda", enabled=True
        )  # Initialize GradScaler for mixed precision
        try:
            for epoch in range(self.epochs):
                self.current_epoch = epoch
                self.model.train()
                epoch_loss = 0.0
                epoch_birads_loss = 0.0  # Accumulate birads loss
                epoch_density_loss = 0.0  # Accumulate density loss
                epoch_findings_loss = 0.0  # Accumulate findings loss
                batch_count = 0
                train_pbar = tqdm(
                    self.train_loader,
                    desc=f"Epoch {epoch+1}/{self.epochs} - Training",
                    leave=True,
                )

                for images, targets in train_pbar:
                    images = images.to(self.device)

                    targets = {
                        "birads": targets["birads"].to(self.device),
                        "density": targets["density"].to(self.device),
                        "findings": targets["findings"].to(self.device),
                    }
                    self.optimizer.zero_grad()

                    with autocast("cuda", enabled=True):
                        # Forward pass
                        # outputs = self.model(images)
                        outputs = self.model(images)
                        # loss = self.density_loss_fn(outputs, targets)
                        loss, loss_dict = self._calculate_loss(outputs, targets)

                    # Backward pass and optimization
                    scaler.scale(loss).backward()
                    scaler.unscale_(self.optimizer)
                    if self.grad_clip and self.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), max_norm=self.grad_clip
                        )
                    scaler.step(self.optimizer)
                    scaler.update()
                    self.scheduler.step()
                    if self.ema is not None:
                        self.ema.update(self.model)

                    epoch_loss += loss.item()

                    epoch_density_loss += loss_dict["density_loss"].item()
                    epoch_birads_loss += loss_dict["birads_loss"].item()
                    epoch_findings_loss += loss_dict.get(
                        "findings_loss", torch.tensor(0.0)
                    ).item()
                    batch_count += 1

                    # Update progress bar postfix
                    lr = self.scheduler.get_last_lr()[-1]
                    # lr = self.scheduler._get_lr(epoch + 1)[0]
                    train_pbar.set_postfix(
                        {
                            "avg_density_loss": f"{epoch_density_loss / batch_count:.4f}",
                            "avg_birads_loss": f"{epoch_birads_loss / batch_count:.4f}",
                            "avg_findings_loss": f"{epoch_findings_loss / batch_count:.4f}",
                            "avg_total_loss": f"{epoch_loss / batch_count:.4f}",
                            "LR": f"{lr:.6f}",
                        }
                    )

                # Step the scheduler after each epoch

                avg_epoch_loss = epoch_loss / len(self.train_loader)
                self.train_losses.append(avg_epoch_loss)
                self.save_loss_plot()

                # Validation
                if self.val_loader:
                    val_loss, metrics = self.validate()
                    self.val_losses.append(val_loss)
                    self.birads_precision_scores.append(metrics["birads_precision"])
                    self.density_precision_scores.append(metrics["density_precision"])
                    self.findings_precision_scores.append(
                        metrics.get("findings_precision", 0.0)
                    )
                    self.birads_recall_scores.append(metrics["birads_recall"])
                    self.density_recall_scores.append(metrics["density_recall"])
                    self.findings_recall_scores.append(
                        metrics.get("findings_recall", 0.0)
                    )
                    self.save_metrics_plots()  # Save plots each epoch

                    # print(
                    #    f"Epoch {epoch+1}/{self.epochs} - Validation Loss: {val_loss:.4f}, "
                    #    f"BiRADS F1: {metrics['birads_f1']:.4f}, Density F1: {metrics['density_f1']:.4f}"
                    # )

                    # Combined F1 over the selected tasks — a better stopping
                    # signal than birads alone since density (and findings, when
                    # trained) also matter. selection_tasks lets an isolated
                    # experiment exclude an untrained head (e.g. findings when
                    # its loss weight is 0) from checkpoint selection.
                    current_birads_f1 = metrics["birads_f1"]
                    combined_f1 = sum(
                        metrics[f"{t}_f1"] for t in self.selection_tasks
                    ) / len(self.selection_tasks)
                    if combined_f1 > best_birads_f1:
                        print(
                            f"Combined F1 improved from {best_birads_f1:.4f} to {combined_f1:.4f}. Saving best model..."
                        )
                        best_birads_f1 = combined_f1
                        self.save(
                            os.path.join(self.model_dir, f"{self.name}_best_model.pth")
                        )
                        self.save_final_metrics_report()  # save only best metrics report
                        early_stopping_counter = 0
                    else:
                        early_stopping_counter += 1
                        if early_stopping_counter >= self.early_stopping_patience:
                            print(
                                f"Stopping early as BIRADS F1 score did not improve for {self.early_stopping_patience} epochs."
                            )
                            self.save(
                                os.path.join(
                                    self.model_dir, f"{self.name}_last_epoch.pth"
                                )
                            )
                            self.save_loss_plot()
                            return  # Stop training early
                self.save(os.path.join(self.model_dir, f"{self.name}_last_epoch.pth"))
            self.save_loss_plot()

            print("Training finished.")
            # Save final loss plots

        except KeyboardInterrupt:
            print("Training interrupted by user. Saving current model state...")
            self.save(
                os.path.join(self.model_dir, f"{self.name}_interrupted_model.pth")
            )
            self.save_loss_plot()
            self.save_metrics_plots()
            print("Model saved.")

        # might return history

    @torch.no_grad()
    def validate(self):
        # Validate the EMA copy if available — typically smoother than the live
        # weights, especially with noisy router gradients.
        eval_model = self.ema.module if self.ema is not None else self.model
        eval_model.eval()

        total_val_loss = 0.0
        val_batch_count = 0

        all_birads_preds, all_birads_targets, all_birads_logits = [], [], []
        all_density_preds, all_density_targets, all_density_logits = [], [], []
        all_findings_preds, all_findings_targets, all_findings_logits = [], [], []

        # Running confusion counts for cheap top-1 accuracy in the postfix.
        # We avoid sklearn here to keep the inner loop fast; full macro
        # precision/recall/F1 are computed once at the end.
        birads_correct = density_correct = findings_correct = 0
        seen = 0

        val_pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {self.current_epoch+1}/{self.epochs} - Validation",
            leave=True,
        )

        for images, targets in val_pbar:
            images = images.to(self.device)
            targets = {
                "birads": targets["birads"].to(self.device),
                "density": targets["density"].to(self.device),
                "findings": targets["findings"].to(self.device),
            }

            outputs = eval_model(images)
            loss, _ = self._calculate_loss(outputs, targets)
            total_val_loss += loss.item()
            val_batch_count += 1

            birads_preds = torch.argmax(outputs["birads_logits"], dim=1)
            density_preds = torch.argmax(outputs["density_logits"], dim=1)
            findings_preds = torch.argmax(outputs["findings_logits"], dim=1)

            birads_correct += (birads_preds == targets["birads"]).sum().item()
            density_correct += (density_preds == targets["density"]).sum().item()
            findings_correct += (findings_preds == targets["findings"]).sum().item()
            seen += targets["birads"].size(0)

            all_birads_logits.append(outputs["birads_logits"].detach().cpu().numpy())
            all_density_logits.append(outputs["density_logits"].detach().cpu().numpy())
            all_findings_logits.append(outputs["findings_logits"].detach().cpu().numpy())

            all_birads_preds.extend(birads_preds.detach().cpu().numpy())
            all_birads_targets.extend(targets["birads"].detach().cpu().numpy())
            all_density_preds.extend(density_preds.detach().cpu().numpy())
            all_density_targets.extend(targets["density"].detach().cpu().numpy())
            all_findings_preds.extend(findings_preds.detach().cpu().numpy())
            all_findings_targets.extend(targets["findings"].detach().cpu().numpy())

            # Postfix now shows live metrics rather than loss values.
            val_pbar.set_postfix(
                {
                    "birads_acc": f"{birads_correct / seen:.4f}",
                    "density_acc": f"{density_correct / seen:.4f}",
                    "findings_acc": f"{findings_correct / seen:.4f}",
                }
            )

        avg_val_loss = total_val_loss / len(self.val_loader)

        # Concatenate batches into single arrays for final macro metrics
        self.final_birads_logits = np.concatenate(all_birads_logits, axis=0)
        self.final_density_logits = np.concatenate(all_density_logits, axis=0)
        self.final_findings_logits = np.concatenate(all_findings_logits, axis=0)

        self.final_birads_targets = np.array(all_birads_targets)
        self.final_density_targets = np.array(all_density_targets)
        self.final_findings_targets = np.array(all_findings_targets)

        self.final_birads_preds = np.argmax(self.final_birads_logits, axis=1)
        self.final_density_preds = np.argmax(self.final_density_logits, axis=1)
        self.final_findings_preds = np.argmax(self.final_findings_logits, axis=1)

        def _macro(y_true, y_pred):
            return (
                precision_score(y_true, y_pred, average="macro", zero_division=0),
                recall_score(y_true, y_pred, average="macro", zero_division=0),
                f1_score(y_true, y_pred, average="macro", zero_division=0),
            )

        birads_precision, birads_recall, birads_f1 = _macro(
            self.final_birads_targets, self.final_birads_preds
        )
        density_precision, density_recall, density_f1 = _macro(
            self.final_density_targets, self.final_density_preds
        )
        findings_precision, findings_recall, findings_f1 = _macro(
            self.final_findings_targets, self.final_findings_preds
        )

        metrics = {
            "birads_precision": birads_precision,
            "density_precision": density_precision,
            "findings_precision": findings_precision,
            "birads_recall": birads_recall,
            "density_recall": density_recall,
            "findings_recall": findings_recall,
            "birads_f1": birads_f1,
            "density_f1": density_f1,
            "findings_f1": findings_f1,
        }

        # Friendly end-of-epoch summary (since the postfix is overwritten)
        print(
            f"  val   "
            f"BIRADS  P={birads_precision:.3f} R={birads_recall:.3f} F1={birads_f1:.3f} | "
            f"Density P={density_precision:.3f} R={density_recall:.3f} F1={density_f1:.3f} | "
            f"Findings P={findings_precision:.3f} R={findings_recall:.3f} F1={findings_f1:.3f}"
        )

        return avg_val_loss, metrics

    def save(self, filename):
        """Saves the model state dict — EMA copy if EMA is enabled."""
        state = (
            self.ema.module.state_dict()
            if self.ema is not None
            else self.model.state_dict()
        )
        torch.save(state, filename)

    def load(self, filename):
        """Loads the model state dictionary."""
        print(f"Loading model from {filename}")
        self.model.load_state_dict(
            torch.load(filename, map_location=self.device, weights_only=True)
        )
        self.model.to(
            self.device
        )  # Ensure model is on the correct device after loading

    def save_loss_plot(self):
        """Saves plots for training and validation losses."""
        epochs = list(
            range(1, self.current_epoch + 2)
        )  # +1 for current epoch, +1 for range end

        plt.figure(figsize=(12, 5))

        # Plot Training Loss
        plt.subplot(1, 2, 1)
        plt.plot(
            epochs[: len(self.train_losses)],
            self.train_losses,
            "b-o",
            label="Training Loss",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.title("Training Loss")
        plt.grid(True)
        plt.legend()

        # Plot Validation Loss (if available)
        if self.val_losses:
            plt.subplot(1, 2, 2)
            plt.plot(
                epochs[: len(self.val_losses)],
                self.val_losses,
                "r-o",
                label="Validation Loss",
            )
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Validation Loss")
            plt.grid(True)
            plt.legend()

        plt.tight_layout()
        plot_path = os.path.join(self.plot_dir, f"{self.name}_losses.png")
        plt.savefig(plot_path)
        # print(f"Loss plots saved to {plot_path}")
        plt.close()

    def save_final_metrics_report(self):
        if not self.val_loader:
            print("Skipping final metrics report: No validation results available.")
            return

        # Helper function to plot ROC curves
        def plot_roc_curve(
            y_true,
            y_score,
            labels,
            task_name,
            plot_dir,
            model_name,
            is_multilabel=False,
        ):
            n_classes = len(labels)
            if is_multilabel:
                # For multi-label, y_true is already in binary indicator format
                y_true_bin = y_true
            else:
                # Binarize the output for multi-class
                y_true_bin = label_binarize(y_true, classes=range(n_classes))

            if y_true_bin.shape[1] != n_classes:
                print(
                    f"Warning: Mismatch in number of classes for ROC curve for {task_name}. Expected {n_classes}, got {y_true_bin.shape[1]}. Skipping ROC plot."
                    f"Warning: Mismatch in number of classes for {task_name}. Expected {n_classes}, got {y_true_bin.shape[1]}. Skipping ROC."
                )
                return None

            if y_true_bin.shape[0] == 0:
                 return None

            # Check for NaNs in scores which cause roc_curve to crash
            if not np.isfinite(y_score).all():
                print(f"Warning: NaNs detected in scores for {task_name}. Skipping ROC plot.")
                return None

            # Compute ROC curve and ROC area for each class
            fpr = dict()
            tpr = dict()
            roc_auc = dict()
            for i in range(n_classes):
                # Handle cases where a class is not present in y_true
                if np.sum(y_true_bin[:, i]) > 0:
                    fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_score[:, i])
                    roc_auc[i] = auc(fpr[i], tpr[i])
                else:
                    fpr[i], tpr[i], roc_auc[i] = [0], [0], 0.0

            # Compute micro-average ROC curve and ROC area
            fpr["micro"], tpr["micro"], _ = roc_curve(
                y_true_bin.ravel(), y_score.ravel()
            )
            roc_auc["micro"] = auc(fpr["micro"], tpr["micro"])

            # Compute macro-average ROC curve and ROC area
            # First aggregate all false positive rates
            all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
            # Then interpolate all ROC curves at this points
            mean_tpr = np.zeros_like(all_fpr)
            for i in range(n_classes):
                if np.sum(y_true_bin[:, i]) > 0:  # Only interp if class exists
                    mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
            # Finally average it and compute AUC
            mean_tpr /= n_classes
            fpr["macro"] = all_fpr
            tpr["macro"] = mean_tpr
            roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

            # Plot all ROC curves
            plt.figure(figsize=(10, 8))
            lw = 2  # line width

            plt.plot(
                fpr["micro"],
                tpr["micro"],
                label=f'micro-average ROC curve (area = {roc_auc["micro"]:0.3f})',
                color="deeppink",
                linestyle=":",
                linewidth=4,
            )

            plt.plot(
                fpr["macro"],
                tpr["macro"],
                label=f'macro-average ROC curve (area = {roc_auc["macro"]:0.3f})',
                color="navy",
                linestyle=":",
                linewidth=4,
            )

            colors = cycle(
                ["aqua", "darkorange", "cornflowerblue", "green", "red", "purple"]
            )
            for i, color in zip(range(n_classes), colors):
                plt.plot(
                    fpr[i],
                    tpr[i],
                    color=color,
                    lw=lw,
                    label=f"ROC curve of class {labels[i]} (area = {roc_auc[i]:0.3f})",
                )

            plt.plot([0, 1], [0, 1], "k--", lw=lw)
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate")
            plt.title(f"{task_name} Multi-class ROC Curve")
            plt.legend(loc="lower right")
            plt.grid(True)
            plt.tight_layout()
            roc_plot_path = os.path.join(
                plot_dir, f"{model_name}_{task_name.lower()}_roc_curve.png"
            )
            plt.savefig(roc_plot_path)
            plt.close()
            return roc_auc  # Return AUCs, maybe add macro AUC to report

        # --- BI-RADS Metrics ---
        try:
            birads_report = classification_report(
                self.final_birads_targets,
                self.final_birads_preds,
                labels=list(range(len(self.birads_labels))),
                target_names=self.birads_labels,
                digits=4,
                zero_division=0,
            )
            # print(birads_report) # Keep printing optional

            # Confusion Matrix (code unchanged)
            cm_birads = confusion_matrix(
                self.final_birads_targets,
                self.final_birads_preds,
                labels=range(len(self.birads_labels)),
            )
            plt.figure(figsize=(10, 8))
            sns.heatmap(
                cm_birads,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=self.birads_labels,
                yticklabels=self.birads_labels,
            )
            plt.xlabel("Predicted Label")
            plt.ylabel("True Label")
            plt.title("BI-RADS Confusion Matrix")
            plt.tight_layout()
            cm_plot_path = os.path.join(
                self.plot_dir, f"{self.name}_birads_confusion_matrix.png"
            )
            plt.savefig(cm_plot_path)
            plt.close()

            # ROC Curve
            birads_auc = None
            if (
                self.final_birads_logits is not None
                and len(self.final_birads_logits) > 0
            ):
                # Concatenate list of batch logits into a single array
                # Calculate probabilities using softmax
                birads_probs = softmax(self.final_birads_logits, axis=1)
                # Plot ROC
                birads_auc = plot_roc_curve(
                    self.final_birads_targets,
                    birads_probs,
                    self.birads_labels,
                    "BI-RADS",
                    self.plot_dir,
                    self.name,
                )

            # Save report to text file (append AUC if calculated)
            report_path = os.path.join(
                self.plot_dir, f"{self.name}_birads_classification_report.txt"
            )
            with open(report_path, "w") as f:
                f.write("BI-RADS Classification Report\n")
                f.write("=" * 30 + "\n")
                f.write(birads_report)
                if birads_auc:
                    f.write("\n\n--- ROC AUC Scores ---\n")
                    f.write(f"Macro-average AUC: {birads_auc['macro']:.4f}\n")
                    f.write(f"Micro-average AUC: {birads_auc['micro']:.4f}\n")
                    for i, label in enumerate(self.birads_labels):
                        f.write(f"AUC for class {label}: {birads_auc[i]:.4f}\n")

        except Exception as e:
            print(f"Error generating BI-RADS metrics: {e}")
            import traceback

            traceback.print_exc()  # Print stack trace for debugging ROC issues

        # --- Density Metrics ---

        try:

            density_report = classification_report(
                self.final_density_targets,
                self.final_density_preds,
                labels=list(range(len(self.density_labels))),
                target_names=self.density_labels,
                digits=4,
                zero_division=0,
            )

            # Confusion Matrix (code unchanged)
            cm_density = confusion_matrix(
                self.final_density_targets,
                self.final_density_preds,
                labels=range(len(self.density_labels)),
            )
            plt.figure(figsize=(8, 6))
            sns.heatmap(
                cm_density,
                annot=True,
                fmt="d",
                cmap="Greens",
                xticklabels=self.density_labels,
                yticklabels=self.density_labels,
            )
            plt.xlabel("Predicted Label")
            plt.ylabel("True Label")
            plt.title("Density Confusion Matrix")
            plt.tight_layout()
            cm_plot_path = os.path.join(
                self.plot_dir, f"{self.name}_density_confusion_matrix.png"
            )
            plt.savefig(cm_plot_path)
            plt.close()

            # ROC Curve
            density_auc = None
            if (
                self.final_density_logits is not None
                and len(self.final_density_logits) > 0
            ):
                # Concatenate list of batch logits into a single array
                # Calculate probabilities using softmax
                density_probs = softmax(self.final_density_logits, axis=1)
                # Plot ROC
                density_auc = plot_roc_curve(
                    self.final_density_targets,
                    density_probs,
                    self.density_labels,
                    "Density",
                    self.plot_dir,
                    self.name,
                )

            # Save report to text file (append AUC if calculated)
            report_path = os.path.join(
                self.plot_dir, f"{self.name}_density_classification_report.txt"
            )
            with open(report_path, "w") as f:
                f.write("Density Classification Report\n")
                f.write("=" * 30 + "\n")
                f.write(density_report)
                if density_auc:
                    f.write("\n\n--- ROC AUC Scores ---\n")
                    f.write(f"Macro-average AUC: {density_auc['macro']:.4f}\n")
                    f.write(f"Micro-average AUC: {density_auc['micro']:.4f}\n")
                    for i, label in enumerate(self.density_labels):
                        f.write(f"AUC for class {label}: {density_auc[i]:.4f}\n")

        except Exception as e:
            print(f"Error generating Density metrics: {e}")
            import traceback

            traceback.print_exc()

        # --- Findings Metrics (single-label, severity-ranked) ---
        try:
            findings_report = classification_report(
                self.final_findings_targets,
                self.final_findings_preds,
                labels=list(range(len(self.findings_labels))),
                target_names=self.findings_labels,
                digits=4,
                zero_division=0,
            )

            # Confusion matrix is now meaningful since findings is single-label
            cm_findings = confusion_matrix(
                self.final_findings_targets,
                self.final_findings_preds,
                labels=range(len(self.findings_labels)),
            )
            plt.figure(figsize=(12, 10))
            sns.heatmap(
                cm_findings,
                annot=True,
                fmt="d",
                cmap="Purples",
                xticklabels=self.findings_labels,
                yticklabels=self.findings_labels,
            )
            plt.xlabel("Predicted Label")
            plt.ylabel("True Label")
            plt.title("Findings Confusion Matrix (most-severe per study)")
            plt.xticks(rotation=45, ha="right")
            plt.yticks(rotation=0)
            plt.tight_layout()
            cm_plot_path = os.path.join(
                self.plot_dir, f"{self.name}_findings_confusion_matrix.png"
            )
            plt.savefig(cm_plot_path)
            plt.close()

            findings_auc = None
            if (
                self.final_findings_logits is not None
                and len(self.final_findings_logits) > 0
            ):
                findings_probs = softmax(self.final_findings_logits, axis=1)
                findings_auc = plot_roc_curve(
                    self.final_findings_targets,
                    findings_probs,
                    self.findings_labels,
                    "Findings",
                    self.plot_dir,
                    self.name,
                )

            report_path = os.path.join(
                self.plot_dir, f"{self.name}_findings_classification_report.txt"
            )
            with open(report_path, "w") as f:
                f.write("Findings Classification Report\n")
                f.write("=" * 30 + "\n")
                f.write(findings_report)
                if findings_auc is not None:
                    f.write("\n\n--- ROC AUC Scores ---\n")
                    f.write(f"Macro-average AUC: {findings_auc['macro']:.4f}\n")
                    f.write(f"Micro-average AUC: {findings_auc['micro']:.4f}\n")
                    for i, label in enumerate(self.findings_labels):
                        if i in findings_auc:
                            f.write(f"AUC for class {label}: {findings_auc[i]:.4f}\n")

        except Exception as e:
            print(f"Error generating Findings metrics: {e}")
            import traceback

            traceback.print_exc()

    def save_metrics_plots(self):
        """Saves plots for validation metrics (Precision and Recall)."""
        # Check if validation happened and scores exist using one of the lists
        if not self.val_loader:
            print("Skipping metrics plot generation: No validation data or scores.")
            return

        epochs = list(
            range(1, self.current_epoch + 2)
        )  # +1 for current epoch, +1 for range end

        num_val_epochs = len(self.val_losses)  # Use val_losses as the reference length
        epochs = epochs[:num_val_epochs]
        birads_prec = self.birads_precision_scores[:num_val_epochs]
        birads_rec = self.birads_recall_scores[:num_val_epochs]
        density_prec = self.density_precision_scores[:num_val_epochs]
        density_rec = self.density_recall_scores[:num_val_epochs]
        findings_prec = self.findings_precision_scores[:num_val_epochs]
        findings_rec = self.findings_recall_scores[:num_val_epochs]

        if not epochs:
            print("Skipping metrics plot generation: No epochs with validation data.")
            return

        # --- Plot 1: BiRADS Precision and Recall ---

        plt.figure(figsize=(8, 5))  # Create a new figure for BiRADS
        plt.plot(
            epochs,
            birads_prec,
            "b-o",
            label="BiRADS Precision",
        )
        plt.plot(
            epochs,
            birads_rec,
            "r-^",  # Different marker for recall
            label="BiRADS Recall",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Score (Macro)")
        plt.title("BiRADS Classification - Precision & Recall")
        plt.grid(True)
        plt.legend()
        plt.ylim(0, 1)  # Keep y-axis between 0 and 1
        plt.tight_layout()
        birads_plot_path = os.path.join(
            self.plot_dir, f"{self.name}_birads_precision_recall.png"
        )
        plt.savefig(birads_plot_path)
        # print(f"BiRADS Precision/Recall plot saved to {birads_plot_path}")
        plt.close()

        # --- Plot 2: Density Precision and Recall ---

        plt.figure(figsize=(8, 5))  # Create a new figure for Density
        plt.plot(
            epochs,
            density_prec,
            "g-o",
            label="Density Precision",
        )
        plt.plot(
            epochs,
            density_rec,
            "m-^",  # Different marker for recall
            label="Density Recall",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Score (Macro)")
        plt.title("Breast Density Classification - Precision & Recall")
        plt.grid(True)
        plt.legend()
        plt.ylim(0, 1)  # Keep y-axis between 0 and 1
        plt.tight_layout()
        density_plot_path = os.path.join(
            self.plot_dir, f"{self.name}_density_precision_recall.png"
        )
        plt.savefig(density_plot_path)
        # print(f"Density Precision/Recall plot saved to {density_plot_path}")
        plt.close()  # Close the figure

        # --- Plot 3: Findings Precision and Recall ---
        plt.figure(figsize=(8, 5))
        plt.plot(
            epochs,
            findings_prec,
            "c-o",
            label="Findings Precision",
        )
        plt.plot(
            epochs,
            findings_rec,
            "y-^",
            label="Findings Recall",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Score (Macro)")
        plt.title("Findings Classification - Precision & Recall")
        plt.grid(True)
        plt.legend()
        plt.ylim(0, 1)
        plt.tight_layout()
        findings_plot_path = os.path.join(
            self.plot_dir, f"{self.name}_findings_precision_recall.png"
        )
        plt.savefig(findings_plot_path)
        plt.close()
