import os
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn.functional as F
from tqdm import tqdm
from hybrid import FocalLoss,BinaryFocalLoss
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
from torch.nn import BCEWithLogitsLoss
from sklearn.preprocessing import label_binarize
import seaborn as sns
import numpy as np
from itertools import cycle
from scipy.special import softmax
from torch.amp import GradScaler, autocast
from timm.scheduler import CosineLRScheduler


@dataclass
class TrainerConfig:
    epochs: int = 10
    lr: float = 1e-4
    weight_decay: float = 0.05
    model_dir: str = "models/"
    plot_dir: str = "plots/"
    name: str = ""
    focal_loss_gamma: float = 2.5
    early_stopping_patience: int = 10
    density_weight: float = 1.0
    binary_weight: float = 1.0


class ClassificationTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        config: TrainerConfig,
    ):
        self.config = config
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

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # if hasattr(torch, "compile"):
        #    self.model = torch.compile(
        #        self.model,
        #        mode="reduce-overhead",  # Options: "reduce-overhead", "max-autotune"
        #    )
        #    print("Model compiled with torch.compile()")
        # else:
        #    print("Warning: PyTorch version <2.0 - torch.compile unavailable")

        self.model.to(self.device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        # 2.09454 0.65678
        class_weights = torch.tensor([0.65678]).to(self.device)
        self.binary_loss = BinaryFocalLoss()
        self.density_loss = FocalLoss(gamma=config.focal_loss_gamma)

        # Scheduler
        # self.scheduler = CosineAnnealingLR(
        #    self.optimizer,
        #    T_max=config.epochs,
        #    eta_min=1e-6,
        # )
        self.scheduler = CosineLRScheduler(
            self.optimizer,
            t_initial=config.epochs,
            lr_min=1e-6,
            warmup_lr_init=0,
            warmup_t=5,  # 10% of epochs for warmup
            cycle_limit=1,
            t_in_epochs=True,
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
        self.recall_scores = []
        self.precision_scores = []
        self.current_epoch = 0

        # Store final validation results
        self.final_binary_preds = []
        self.final_binary_targets = []
        self.final_binary_logits = []
        self.final_density_preds = []
        self.final_density_targets = []
        self.final_density_logits = []

        # Create directories
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.plot_dir, exist_ok=True)

    def _calculate_loss(self, outputs, targets):
        """Calculates the combined weighted loss."""
        birads_logits = outputs["birads_logits"]
        # density_logits = outputs["density_logits"]

        birads_target = targets["birads"]
        # density_target = targets["density"]

        # birads_loss = self.birads_loss_fn(birads_logits, birads_target)
        density_loss = self.binary_loss(density_logits, density_target)

        total_loss = density_loss
        # total_loss = (
        #    self.birads_loss_weight * birads_loss
        #    + self.density_loss_weight * density_loss
        # )

        return total_loss, {
            # "birads_loss": birads_loss,
            "density_loss": density_loss,
            "total_loss": total_loss,
        }

    def train(self):
        best_f1 = 0.0
        early_stopping_counter = 0
        scaler = GradScaler(
            "cuda", enabled=True
        )  # Initialize GradScaler for mixed precision
        try:
            for epoch in range(self.epochs):
                self.current_epoch = epoch
                self.model.train()
                epoch_loss = 0.0
                batch_count = 0
                train_pbar = tqdm(
                    self.train_loader,
                    desc=f"Epoch {epoch+1}/{self.epochs} - Training",
                    leave=True,
                )

                for images, targets in train_pbar:
                    images = images.to(self.device)
                    # targets = targets.to(self.device)
                    targets = {k: v.to(self.device) for k, v in targets.items()}

                    self.optimizer.zero_grad()

                    with autocast("cuda", enabled=True):
                        # Forward pass
                        outputs = self.model(images)
                        binary_loss = self.binary_loss(
                            outputs["binary_logits"], targets["binary"]
                        )
                        density_loss = self.density_loss(
                            outputs["density_logits"], targets["density"]
                        )

                    # Backward pass and optimization
                    loss = (self.config.binary_weight * binary_loss) + (
                        self.config.density_weight * density_loss
                    )
                    scaler.scale(loss).backward()

                    scaler.unscale_(self.optimizer)  # Unscale gradients
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    scaler.step(self.optimizer)
                    scaler.update()

                    epoch_loss += loss.item()
                    batch_count += 1

                    # Update progress bar postfix
                    lr = self.scheduler._get_lr(epoch + 1)[0]
                    train_pbar.set_postfix(
                        {
                            "avg_loss": f"{epoch_loss / batch_count:.4f}",
                            "LR": f"{lr:.6f}",
                        }
                    )

                # Step the scheduler after each epoch
                self.scheduler.step(epoch=epoch + 1)

                avg_epoch_loss = epoch_loss / len(self.train_loader)
                self.train_losses.append(avg_epoch_loss)
                self.save_loss_plot()

                # Validation
                if self.val_loader:
                    val_loss, metrics = self.validate()
                    self.val_losses.append(val_loss)
                    self.precision_scores.append(metrics["binary_precision"])
                    self.recall_scores.append(metrics["binary_recall"])
                    self.save_metrics_plots()  # Save plots each epoch

                    current_f1 = metrics["binary_f1"]
                    if current_f1 > best_f1:
                        print(
                            f"F1 score improved from {best_f1:.4f} to {current_f1:.4f}. Saving best model..."
                        )
                        best_f1 = current_f1
                        self.save(
                            os.path.join(self.model_dir, f"{self.name}_best_model.pth")
                        )
                        self.save_final_metrics_report()  # save only best metrics report
                        early_stopping_counter = 0
                    else:
                        early_stopping_counter += 1
                        if early_stopping_counter >= self.early_stopping_patience:
                            print(
                                f"Stopping early as F1 score did not improve for {self.early_stopping_patience} epochs."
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
        self.model.eval()

        total_val_loss = 0.0
        all_binary_preds = []
        all_binary_targets = []
        all_binary_logits = []
        all_density_preds = []
        all_density_targets = []
        all_density_logits = []

        val_pbar = tqdm(
            self.val_loader,
            desc=f"Epoch {self.current_epoch+1}/{self.epochs} - Validation",
            leave=True,
        )

        for images, targets in val_pbar:
            images = images.to(self.device)
            # targets = targets.to(self.device)
            targets = {k: v.to(self.device) for k, v in targets.items()}

            with autocast("cuda", enabled=True):
                outputs = self.model(images)
                binary_loss = self.binary_loss(
                    outputs["binary_logits"], targets["binary"]
                )
                density_loss = self.density_loss(
                    outputs["density_logits"], targets["density"]
                )
                loss = (self.config.binary_weight * binary_loss) + (
                    self.config.density_weight * density_loss
                )

            total_val_loss += loss.item()

            # Get predictions
            preds = (outputs["binary_logits"] > 0.5).float()
            density_probs = F.softmax(outputs["density_logits"], dim=1)
            density_preds = torch.argmax(density_probs, dim=1)

            # Store predictions,targets,and logits for metric calculation
            all_binary_preds.extend(preds.cpu().numpy())
            all_binary_logits.append(outputs["binary_logits"].cpu().numpy())
            all_binary_targets.extend(targets["binary"].cpu().numpy())

            all_density_preds.extend(density_preds.cpu().numpy())
            all_density_targets.extend(targets["density"].cpu().numpy())
            all_density_logits.extend(outputs["density_logits"].cpu().numpy())

            binary_precision = precision_score(
                all_binary_targets, all_binary_preds, average="binary", zero_division=0
            )
            binary_recall = recall_score(
                all_binary_targets, all_binary_preds, average="binary", zero_division=0
            )
            # Update progress bar postfix (optional)
            val_pbar.set_postfix(
                {
                    "avg_loss": f"{total_val_loss / len(val_pbar):.4f}",
                    "recall": f"{binary_recall:.4f}",
                    "precision": f"{binary_precision:.4f}",
                }
            )

        avg_val_loss = total_val_loss / len(self.val_loader)

        binary_precision = precision_score(
            all_binary_targets, all_binary_preds, average="macro", zero_division=0
        )
        binary_recall = recall_score(
            all_binary_targets, all_binary_preds, average="macro", zero_division=0
        )
        binary_f1 = f1_score(
            all_binary_targets, all_binary_preds, average="macro", zero_division=0
        )

        density_precision = precision_score(
            all_density_targets, all_density_preds, average="macro", zero_division=0
        )
        density_recall = recall_score(
            all_density_targets, all_density_preds, average="macro", zero_division=0
        )
        density_f1 = f1_score(
            all_density_targets, all_density_preds, average="macro", zero_division=0
        )

        self.final_density_preds = all_density_preds
        self.final_density_targets = all_density_targets
        self.final_density_logits = all_density_logits
        self.final_binary_preds = all_binary_preds
        self.final_binary_targets = all_binary_targets
        self.final_binary_logits = all_binary_logits

        metrics = {
            "binary_precision": binary_precision,
            "binary_recall": binary_recall,
            "binary_f1": binary_f1,
            "density_precision": density_precision,
            "density_recall": density_recall,
            "density_f1": density_f1,
        }

        return avg_val_loss, metrics

    def save(self, filename):
        """Saves the model state dictionary."""
        torch.save(self.model.state_dict(), filename)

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
        """Saves a single plot for training and validation losses."""
        epochs = list(
            range(1, self.current_epoch + 2)
        )  # +1 for current epoch, +1 for range end

        plt.figure(figsize=(10, 6))

        # Plot Training Loss
        plt.plot(
            epochs[: len(self.train_losses)],
            self.train_losses,
            "b-o",
            label="Training Loss",
        )

        # Plot Validation Loss (if available)
        if self.val_losses:
            plt.plot(
                epochs[: len(self.val_losses)],
                self.val_losses,
                "r-o",
                label="Test Loss",
            )

        plt.title(f"{self.name} - Training & Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()

        plot_path = os.path.join(self.plot_dir, f"{self.name}_losses.png")
        plt.savefig(plot_path)
        plt.close()

    def save_final_metrics_report(self):
        if not self.val_loader or not hasattr(self, "final_binary_targets"):
            print("Skipping final metrics report: No validation results available.")
            return

        # --- Binary Classification Metrics ---
        try:
            binary_report = classification_report(
                self.final_binary_targets,
                self.final_binary_preds,
                labels=[0, 1],
                target_names=["Benign", "Malignant"],
                digits=4,
                zero_division=0,
            )

            density_report = classification_report(
                self.final_density_targets,
                self.final_density_preds,
                labels=[0, 1, 2, 3],
                target_names=["A", "B", "C", "D"],
                digits=4,
                zero_division=0,
            )

            # Confusion Matrix
            cm = confusion_matrix(self.final_binary_targets, self.final_binary_preds)
            plt.figure(figsize=(8, 6))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=["Benign", "Cancer"],
                yticklabels=["Benign", "Cancer"],
            )
            plt.xlabel("Predicted Label")
            plt.ylabel("True Label")
            plt.title(f"{self.name} Confusion Matrix")
            plt.tight_layout()
            cm_plot_path = os.path.join(
                self.plot_dir, f"{self.name}_confusion_matrix.png"
            )
            plt.savefig(cm_plot_path)
            plt.close()

            # ROC Curve
            roc_auc = None
            if self.final_binary_logits:
                all_binary_logits_np = np.concatenate(self.final_binary_logits, axis=0)
                fpr, tpr, _ = roc_curve(self.final_binary_targets, all_binary_logits_np)
                roc_auc = auc(fpr, tpr)

                plt.figure(figsize=(8, 6))
                lw = 2
                plt.plot(
                    fpr,
                    tpr,
                    color="darkorange",
                    lw=lw,
                    label=f"ROC curve (area = {roc_auc:0.3f})",
                )
                plt.plot([0, 1], [0, 1], color="navy", lw=lw, linestyle="--")
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title(f"{self.name} Receiver Operating Characteristic")
                plt.legend(loc="lower right")
                plt.grid(True)
                plt.tight_layout()
                roc_plot_path = os.path.join(
                    self.plot_dir, f"{self.name}_roc_curve.png"
                )
                plt.savefig(roc_plot_path)
                plt.close()

            # Save report to text file
            report_path = os.path.join(
                self.plot_dir, f"{self.name}_classification_report.txt"
            )
            with open(report_path, "w") as f:
                f.write("Binary Classification Report\n")
                f.write("=" * 30 + "\n")
                f.write(binary_report)
                f.write("\n\nDensity Classification Report\n")
                f.write("=" * 30 + "\n")
                f.write(density_report)
                if roc_auc is not None:
                    f.write("\n\n--- ROC AUC Score ---\n")
                    f.write(f"AUC: {roc_auc:.4f}\n")

        except Exception as e:
            print(f"Error generating metrics: {e}")
            import traceback

            traceback.print_exc()

    def save_metrics_plots(self):
        """Saves plots for validation metrics (Precision and Recall)."""
        if not self.val_loader or not self.precision_scores or not self.recall_scores:
            print("Skipping metrics plot generation: No validation data or scores.")
            return

        epochs = list(range(1, len(self.precision_scores) + 1))

        plt.figure(figsize=(10, 6))
        plt.plot(
            epochs,
            self.precision_scores,
            "b-o",
            label="Precision",
        )
        plt.plot(
            epochs,
            self.recall_scores,
            "r-^",
            label="Recall",
        )
        plt.xlabel("Epoch")
        plt.ylabel("Score")
        plt.title(f"{self.name} - Validation Precision & Recall")
        plt.grid(True)
        plt.legend()
        plt.ylim(0, 1.05)
        plt.tight_layout()
        plot_path = os.path.join(self.plot_dir, f"{self.name}_precision_recall.png")
        plt.savefig(plot_path)
        plt.close()
