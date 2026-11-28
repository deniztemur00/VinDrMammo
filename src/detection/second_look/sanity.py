import argparse
import json
import random
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torchvision.ops import box_iou

from src.detection.config import PROJECT_ROOT
from src.detection.engine import seed_everything
from src.detection.second_look.config import SecondLookConfig
from src.detection.second_look.crops import canvas_to_native, crop_windows, cut_crops, stack_natives
from src.detection.second_look.data import SecondLookDataset
from src.detection.second_look.engine import SecondLookTrainer
from src.detection.second_look.sampling import KIND_NAMES

SCRATCH = PROJECT_ROOT / ".scratch/second_look_2026-11-06"
BASELINE_WEIGHTS = Path(
    "/home/deniztemur/Results/PriorKnowledge/retinanet_r50_fpn_v2_four_class_e40_baseline_fold0/models/last/model.pt"
)
ALIGNMENT_IMAGES = 12


def sanity_trainer(**overrides) -> SecondLookTrainer:
    cfg = SecondLookConfig(output_dir=str(SCRATCH), run_name="sanity", num_workers=8, **overrides)
    return SecondLookTrainer(cfg)


def gt_crop_pair(image: torch.Tensor, target: dict, cfg: SecondLookConfig) -> tuple[np.ndarray, np.ndarray, float, float]:
    boxes, scale = target["boxes"][:1], target["native_scale"]
    windows = crop_windows(canvas_to_native(boxes, scale), target["mm_per_px"], cfg.crop_context, cfg.min_crop_mm)
    native_crop = cut_crops(stack_natives([target["native"]]), [windows], cfg.crop_size)[0, 0]
    canvas_crop = cut_crops(image[None, :1], [windows * scale.repeat(2)], cfg.crop_size)[0, 0]
    correlation = float(np.corrcoef(native_crop.ravel(), canvas_crop.ravel())[0, 1])
    side_mm = float((windows[0, 2] - windows[0, 0]) * target["mm_per_px"])
    return native_crop.numpy(), canvas_crop.numpy(), correlation, side_mm


def check_alignment(trainer: SecondLookTrainer) -> None:
    cfg = trainer.cfg
    records = trainer.splits["train"]
    rng = np.random.default_rng(cfg.seed)
    picked = []
    for (laterality, view), group in records[records.is_positive].groupby(["laterality", "view_position"]):
        picked += rng.choice(group.index.to_numpy(), ALIGNMENT_IMAGES // 4, replace=False).tolist()
    rows = []
    fig, axes = plt.subplots(4, len(picked), figsize=(2 * len(picked), 8.5))
    for augment, row_offset in ((False, 0), (True, 2)):
        dataset = SecondLookDataset(records, cfg.image_root, cfg.canvas_hw, augment, trainer.mm_per_px["train"])
        for column, idx in enumerate(picked):
            torch.manual_seed(idx), np.random.seed(idx), random.seed(idx)
            image, target = dataset[idx]
            correlation, shift = global_alignment_from(image, target)
            if not len(target["boxes"]):
                continue
            native_crop, canvas_crop, crop_corr, side_mm = gt_crop_pair(image, target, cfg)
            rows.append({
                "augment": augment, "image_id": records.image_id[idx][:8], "view": f"{records.laterality[idx]}-{records.view_position[idx]}",
                "global_corr": round(correlation, 4), "shift_canvas_px": tuple(round(s, 2) for s in shift),
                "gt_crop_corr": round(crop_corr, 4), "crop_side_mm": round(side_mm, 1),
            })
            axes[row_offset, column].imshow(native_crop, cmap="gray", vmin=0, vmax=1)
            axes[row_offset + 1, column].imshow(canvas_crop, cmap="gray", vmin=0, vmax=1)
            axes[row_offset, column].set_title(f"{rows[-1]['view']} {side_mm:.0f}mm\n{'aug' if augment else 'raw'} r={crop_corr:.3f}", fontsize=8)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    for row, label in enumerate(["native", "canvas", "native aug", "canvas aug"]):
        axes[row, 0].set_ylabel(label)
    fig.tight_layout()
    fig.savefig(SCRATCH / "crop_alignment.png", dpi=110)
    table = pd.DataFrame(rows)
    table.to_csv(SCRATCH / "crop_alignment.csv", index=False)
    print(table.to_string(index=False))


def global_alignment_from(image: torch.Tensor, target: dict) -> tuple[float, tuple[float, float]]:
    native = target["native"].numpy()
    sx, sy = target["native_scale"].tolist()
    height, width = round(native.shape[0] * sy), round(native.shape[1] * sx)
    down = cv2.resize(native, (width, height), interpolation=cv2.INTER_AREA).astype(np.float64) / 255
    canvas = image[0].numpy().astype(np.float64)[:height, :width]
    shift, _ = cv2.phaseCorrelate(canvas, down)
    return float(np.corrcoef(canvas.ravel(), down.ravel())[0, 1]), shift


def load_baseline_stage1(trainer: SecondLookTrainer) -> None:
    state = torch.load(BASELINE_WEIGHTS, map_location="cpu")
    missing, unexpected = trainer.model.load_state_dict(state, strict=False)
    if unexpected or any(not key.startswith("second_look.") for key in missing):
        raise RuntimeError(f"baseline weights do not match stage 1: unexpected {unexpected[:3]}")
    print(f"loaded baseline fold-0 stage 1 ({len(state)} tensors)")


def check_sampling(trainer: SecondLookTrainer, batches: int) -> None:
    load_baseline_stage1(trainer)
    trainer.model.train()
    rows = []
    with torch.no_grad():
        for batch_idx, (images, targets) in enumerate(trainer.train_loader):
            if batch_idx >= batches:
                break
            outputs = trainer.forward_batch(images, targets)
            for sampled, target in zip(outputs.sampled, targets):
                gt = target["boxes"].to(trainer.device)
                best_iou = box_iou(sampled.boxes, gt).amax(dim=1) if len(gt) else torch.zeros(len(sampled.boxes), device=trainer.device)
                windows = crop_windows(canvas_to_native(sampled.boxes, target["native_scale"].to(trainer.device)), target["mm_per_px"], trainer.cfg.crop_context, trainer.cfg.min_crop_mm)
                for kind, label, iou, side in zip(sampled.kinds.tolist(), sampled.labels.tolist(), best_iou.tolist(), ((windows[:, 2] - windows[:, 0]) * target["mm_per_px"]).tolist()):
                    rows.append({"image_positive": bool(len(gt)), "kind": KIND_NAMES[kind], "label": label, "best_iou": iou, "crop_mm": side})
    frame = pd.DataFrame(rows)
    frame.to_csv(SCRATCH / "sampling_stats.csv", index=False)
    print(f"\n{batches} batches, {len(frame)} ROIs, {len(frame) / batches / trainer.cfg.batch_size:.2f} ROIs/image")
    print("\nROI counts by image type x kind x label (1 pos, 0 neg, -1 ignored):")
    print(frame.pivot_table(index=["image_positive", "kind"], columns="label", values="best_iou", aggfunc="count", fill_value=0))
    print(f"\npositive fraction among labelled ROIs: {(frame.label == 1).sum() / (frame.label >= 0).sum():.3f}")
    print("\nbest IoU with GT by kind (positive images) quantiles 5/25/50/75/95:")
    for kind, group in frame[frame.image_positive].groupby("kind"):
        print(f"  {kind:18s} {np.percentile(group.best_iou, [5, 25, 50, 75, 95]).round(2)}")
    print("\ncrop side mm by kind quantiles 5/25/50/75/95:")
    for kind, group in frame.groupby("kind"):
        print(f"  {kind:18s} {np.percentile(group.crop_mm, [5, 25, 50, 75, 95]).round(1)}")


def gradient_norm(module: torch.nn.Module) -> float:
    grads = [p.grad.float().norm() for p in module.parameters() if p.grad is not None]
    return float(torch.stack(grads).norm()) if grads else 0.0


def check_gradients(trainer: SecondLookTrainer) -> None:
    trainer.model.train()
    images, targets = next(iter(trainer.train_loader))
    stage1, stage2 = trainer.model.model, trainer.model.second_look
    for name, pick in (("stage-2 loss only", ["second_look"]), ("stage-1 loss only", ["classification", "bbox_regression"]), ("total", None)):
        trainer.model.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        outputs = trainer.forward_batch(images, targets)
        loss = outputs.loss if pick is None else sum(outputs.loss_dict[k] for k in pick)
        loss.backward()
        print(f"{name:18s} losses={ {k: round(v.item(), 4) for k, v in outputs.loss_dict.items()} } finite={bool(torch.isfinite(outputs.loss))} "
              f"|grad| stage1={gradient_norm(stage1):.4g} stage2={gradient_norm(stage2):.4g} peak={torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        stats = outputs.stats
        del outputs, loss
    print(f"stats: { {k: round(v, 3) for k, v in stats.items()} }")
    trainer.model.zero_grad(set_to_none=True)


def smoke(trainer: SecondLookTrainer) -> None:
    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    losses = trainer.train_one_epoch(0)
    train_seconds = time.time() - start
    steps = trainer._batches_per_epoch()
    print(f"train {steps} batches: {train_seconds / steps:.3f} s/batch, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB allocated, "
          f"{torch.cuda.max_memory_reserved() / 2**30:.2f} GiB reserved")
    print(f"losses: { {k: round(v, 4) for k, v in losses.items()} }")
    full_batches = len(trainer.train_loader)
    start = time.time()
    metrics, predictions, _ = trainer.evaluate(trainer.ema.module, trainer.val_loader)
    eval_seconds = time.time() - start
    proposals = np.array([len(p["boxes"]) for p in predictions])
    print(f"eval {len(predictions)} images: {eval_seconds / 60:.1f} min, proposals/image mean {proposals.mean():.1f} max {proposals.max()}")
    print(f"projected epoch: {(train_seconds / steps * full_batches + eval_seconds) / 60:.1f} min ({full_batches} batches); "
          f"40 epochs {40 * (train_seconds / steps * full_batches + eval_seconds) / 3600:.1f} h")
    print(json.dumps({k: round(v, 4) for k, v in metrics.items() if k.startswith(("agnostic", "map50", "froc@0.5"))}, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("check", choices=["alignment", "sampling", "gradients", "smoke"])
    parser.add_argument("--batches", type=int, default=200)
    args = parser.parse_args()
    SCRATCH.mkdir(parents=True, exist_ok=True)
    seed_everything(3407)
    overrides = {"max_steps_per_epoch": args.batches} if args.check == "smoke" else {}
    trainer = sanity_trainer(**overrides)
    {"alignment": check_alignment, "gradients": check_gradients, "smoke": smoke}.get(
        args.check, lambda t: check_sampling(t, args.batches)
    )(trainer)


if __name__ == "__main__":
    main()
