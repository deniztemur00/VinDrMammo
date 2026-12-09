from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_convert, nms
from transformers import AutoModelForObjectDetection

from src.detection.config import DetectionConfig
from src.detection.data import MammoDetectionDataset, collate, load_records
from src.detection.model import pixel_normalizer
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig
from src.detection.prior_knowledge_detection.folds import prior_splits
from src.detection.sota.config import SotaConfig


def _detection_cfg_for_stage1(cfg: SotaConfig) -> PriorDetectionConfig:
    return PriorDetectionConfig(
        csv_path=cfg.csv_path,
        image_root=cfg.image_root,
        class_set=cfg.class_set,
        fold=cfg.fold,
        num_folds=cfg.num_folds,
        seed=cfg.seed,
        fold_reference_csv=cfg.fold_reference_csv,
        model_name=cfg.stage1_model_name,
        input_mode=cfg.stage1_input_mode,
        canvas_height=cfg.canvas_height,
        canvas_width=cfg.canvas_width,
    )


@torch.inference_mode()
def extract_proposals_batch(
    model: torch.nn.Module,
    pixels: torch.Tensor,
    canvas_hw: tuple[int, int],
    nms_iou: float,
    top_k: int,
    amp_dtype: torch.dtype,
) -> list[dict[str, torch.Tensor]]:
    h_can, w_can = canvas_hw
    scale_vec = pixels.new_tensor([w_can, h_can, w_can, h_can], dtype=torch.float32)
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=pixels.is_cuda):
        outputs = model(pixel_values=pixels)
    logits_b = outputs.logits.float()
    boxes_b = box_convert(outputs.pred_boxes.float(), "cxcywh", "xyxy") * scale_vec

    batch_out = []
    for q_logits, q_boxes in zip(logits_b, boxes_b):
        probs = q_logits.sigmoid()
        max_scores, win_labels = probs.max(dim=1)
        keep = nms(q_boxes, max_scores, nms_iou)[:top_k]
        batch_out.append({
            "boxes_canvas": q_boxes[keep].cpu(),
            "logits": q_logits[keep].cpu(),
            "scores": max_scores[keep].cpu(),
            "labels": win_labels[keep].cpu(),
        })
    return batch_out


@torch.inference_mode()
def extract_split_proposals(
    model: torch.nn.Module,
    normalize,
    records: pd.DataFrame,
    cfg: SotaConfig,
    device: torch.device,
    split_name: str,
) -> dict[str, dict[str, np.ndarray]]:
    ds = MammoDetectionDataset(
        records, cfg.image_root, cfg.canvas_hw, augment=False, input_mode=cfg.stage1_input_mode
    )
    loader = DataLoader(
        ds, batch_size=8, shuffle=False, num_workers=cfg.num_workers, pin_memory=True, collate_fn=collate
    )
    amp_dtype = getattr(torch, cfg.amp_dtype)
    results: dict[str, dict[str, np.ndarray]] = {}
    t0 = time.time()
    seen = 0

    for images, targets in loader:
        pixels = normalize(images.to(device, non_blocking=True))
        batch_out = extract_proposals_batch(
            model, pixels, cfg.canvas_hw, cfg.proposal_nms_iou, cfg.proposals_top_k, amp_dtype
        )
        for target, det in zip(targets, batch_out):
            rec = records.iloc[target["index"]]
            kb = det["boxes_canvas"].numpy().astype(np.float32) / float(target["scale"])
            if target["mirrored"]:
                sw = float(target["source_width"])
                unmir = kb.copy()
                unmir[:, [0, 2]] = sw - kb[:, [2, 0]]
                kb = unmir
            results[rec.image_id] = {
                "boxes": kb,
                "logits": det["logits"].numpy().astype(np.float32),
                "scores": det["scores"].numpy().astype(np.float32),
                "labels": det["labels"].numpy().astype(np.int64),
                "source_width": np.int32(target["source_width"]),
            }
            seen += 1
        if seen % 2000 < 8 or seen == len(records):
            el = time.time() - t0
            print(f"  [{split_name}] {seen:5d}/{len(records)} ({seen / max(el, 1e-6):.1f} img/s, elapsed={el:.0f}s)", flush=True)
    return results


def extract_or_load_fold_proposals(cfg: SotaConfig, device: torch.device) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    cache_path = cfg.proposals_path
    if cache_path.exists():
        print(f"Loading cached Stage-1 proposals from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    s1_cfg = _detection_cfg_for_stage1(cfg)
    splits = prior_splits(load_records(s1_cfg), s1_cfg)
    model = AutoModelForObjectDetection.from_pretrained(Path(cfg.stage1_checkpoint)).to(device).eval()
    normalize = pixel_normalizer(DetectionConfig(model_name=cfg.stage1_model_name, input_mode=cfg.stage1_input_mode))

    print(f"Extracting Stage-1 RT-DETRv2 proposals + 4-class logits from {cfg.stage1_checkpoint}...", flush=True)
    val_props = extract_split_proposals(model, normalize, splits["val"], cfg, device, "val")
    train_props = extract_split_proposals(model, normalize, splits["train"], cfg, device, "train")

    bundle = {"train": train_props, "val": val_props, "class_names": cfg.class_names}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, cache_path)
    print(f"Saved {cache_path} (train={len(train_props)}, val={len(val_props)})", flush=True)
    return bundle
