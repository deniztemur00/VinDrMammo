from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.ops import nms
from transformers import AutoModelForObjectDetection

from src.detection.config import DetectionConfig
from src.detection.data import fit_to_canvas, pad_to_canvas
from src.detection.model import pixel_normalizer
from src.detection.sota.config import SotaConfig
from src.detection.sota.data import canonicalize_image_and_boxes, cut_dual_native_crops
from src.detection.sota.model import DualContextStage2, fuse_predictions
from src.detection.sota.proposals import extract_proposals_batch


class SingleImageSotaPipeline:
    def __init__(
        self,
        stage1_dir: Path,
        stage2_dir: Path,
        cfg: SotaConfig | None = None,
        device: str = "cuda",
    ) -> None:
        self.cfg = cfg or SotaConfig()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.amp_dtype = getattr(torch, self.cfg.amp_dtype)
        self.stage1 = AutoModelForObjectDetection.from_pretrained(Path(stage1_dir)).to(self.device).eval()
        self.stage2 = DualContextStage2.from_pretrained(Path(stage2_dir)).to(self.device).eval()
        self.normalize = pixel_normalizer(
            DetectionConfig(model_name=self.cfg.stage1_model_name, input_mode=self.cfg.stage1_input_mode)
        )
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def _preprocess_stage1(self, canon_gray: np.ndarray) -> tuple[torch.Tensor, float]:
        resized, _, scale = fit_to_canvas(canon_gray, np.zeros((0, 4), dtype=np.float32), self.cfg.canvas_hw)
        if self.cfg.stage1_input_mode == "grayscale_3x":
            three = np.repeat(resized[..., None], 3, axis=-1)
        else:
            three = np.stack([resized, self.clahe.apply(resized), cv2.GaussianBlur(resized, (5, 5), 1.0)], axis=-1)
        canvas = pad_to_canvas(three, self.cfg.canvas_hw)
        tensor = torch.from_numpy(canvas).permute(2, 0, 1).float().div_(255.0)[None]
        return self.normalize(tensor.to(self.device)), scale

    @torch.inference_mode()
    def predict(
        self,
        image_path: Path | str,
        laterality: str = "L",
        mm_per_px: float = 0.085,
        stage1_weight: float | None = None,
    ) -> dict[str, dict[str, np.ndarray]]:
        cfg = self.cfg
        w_s1 = cfg.stage1_fusion_weight if stage1_weight is None else stage1_weight
        raw = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        canon_img, _ = canonicalize_image_and_boxes(raw, np.zeros((0, 4), np.float32), laterality)
        width_orig = float(raw.shape[1])

        pixels, scale = self._preprocess_stage1(canon_img)
        det = extract_proposals_batch(
            self.stage1, pixels, cfg.canvas_hw, cfg.proposal_nms_iou, cfg.proposals_top_k, self.amp_dtype
        )[0]
        boxes_can = det["boxes_canvas"].numpy().astype(np.float32) / float(scale)
        s1_logits = det["logits"]

        if len(boxes_can) == 0:
            empty_b = np.zeros((0, 4), dtype=np.float32)
            empty_s = np.zeros((0,), dtype=np.float32)
            empty_l = np.zeros((0,), dtype=np.int64)
            return {
                "agnostic": {"boxes": empty_b, "scores": empty_s, "labels": empty_l},
                "four_class": {"boxes": empty_b, "scores": empty_s, "labels": empty_l},
            }

        c_tight, c_wide = cut_dual_native_crops(canon_img, boxes_can, mm_per_px, cfg, device=self.device)
        zo_parts, zc_parts = [], []
        for t_p, w_p in zip(c_tight.split(cfg.inference_crop_chunk), c_wide.split(cfg.inference_crop_chunk)):
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
                zo, zc = self.stage2(t_p, w_p)
            zo_parts.append(zo.float().cpu())
            zc_parts.append(zc.float().cpu())
        s2_obj = torch.cat(zo_parts, dim=0)
        s2_cls = torch.cat(zc_parts, dim=0)

        agn_p, cls_p = fuse_predictions(
            s1_logits, s2_obj, s2_cls,
            stage1_weight=w_s1, cls_mode=cfg.cls_fusion_mode, cls_logit_weight=cfg.cls_logit_weight,
        )

        # Unmirror boxes back into the input image's original coordinates
        boxes_out = boxes_can.copy()
        if laterality == "R":
            boxes_out[:, [0, 2]] = width_orig - boxes_can[:, [2, 0]]
        boxes_t = torch.from_numpy(boxes_out)

        keep_agn = nms(boxes_t, agn_p, cfg.proposal_nms_iou)
        agn_out = {
            "boxes": boxes_t[keep_agn].numpy(),
            "scores": agn_p[keep_agn].numpy(),
            "labels": det["labels"][keep_agn].numpy(),
        }

        pb, ps, pl = [], [], []
        for c in range(len(cfg.class_names)):
            sc = cls_p[:, c]
            k = nms(boxes_t, sc, 0.5)
            pb.append(boxes_t[k])
            ps.append(sc[k])
            pl.append(torch.full((len(k),), c, dtype=torch.int64))
        pb_a, ps_a, pl_a = torch.cat(pb), torch.cat(ps), torch.cat(pl)
        order = ps_a.argsort(descending=True)[:100]
        four_out = {
            "boxes": pb_a[order].numpy(),
            "scores": ps_a[order].numpy(),
            "labels": pl_a[order].numpy(),
        }
        return {"agnostic": agn_out, "four_class": four_out}
