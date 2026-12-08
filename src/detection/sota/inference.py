from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from torchvision.ops import box_iou, nms
from transformers import AutoModelForObjectDetection

from src.detection.config import DetectionConfig
from src.detection.data import MammoDetectionDataset, collate, fit_to_canvas, mirror_horizontally, pad_to_canvas
from src.detection.model import pixel_normalizer
from src.detection.sota.config import SotaConfig
from src.detection.sota.data import canonicalize_image_and_boxes, cut_dual_native_crops
from src.detection.sota.model import DualContextStage2, LOGIT_EPS, fuse_predictions
from src.detection.sota.proposals import extract_proposals_batch

DEFAULT_RESULTS_ROOT = Path("/home/deniztemur/Results/PriorKnowledge")


def default_five_fold_checkpoints(
    results_root: Path | str = DEFAULT_RESULTS_ROOT,
) -> tuple[list[Path], list[Path]]:
    root = Path(results_root)
    stage1_dirs = [root / f"rtdetrv2_r50_four_class_e24_fold{f}" / "models" / "last" for f in range(5)]
    stage2_dirs: list[Path] = []
    for f in range(5):
        run_dir = root / f"dual_context_stage2_rtdetrv2_e8_fold{f}" / "models"
        last_dir = run_dir / "last"
        stage2_dirs.append(last_dir if (last_dir / "model.pt").exists() else run_dir / "last_ema.pt")
    return stage1_dirs, stage2_dirs


def load_stage2_checkpoint(
    checkpoint_path: Path | str,
    cfg: SotaConfig,
    device: torch.device,
) -> DualContextStage2:
    path = Path(checkpoint_path)
    if path.is_dir() and (path / "model.pt").exists():
        model = DualContextStage2.from_pretrained(path)
    else:
        weights_file = path / "last_ema.pt" if path.is_dir() else path
        model = DualContextStage2.from_config(cfg, pretrained=False)
        model.load_state_dict(torch.load(weights_file, map_location="cpu", weights_only=True))
    return model.to(device).eval()


def unflip_canvas_boxes_vertical(boxes_canvas: np.ndarray, resized_h: float) -> np.ndarray:
    out = boxes_canvas.copy()
    if len(out) == 0:
        return out
    y1, y2 = out[:, 1].copy(), out[:, 3].copy()
    out[:, 1] = float(resized_h) - y2
    out[:, 3] = float(resized_h) - y1
    return out


def wbf_fuse_passes(
    passes: Sequence[dict[str, np.ndarray]],
    cluster_iou: float = 0.55,
    final_nms_iou: float = 0.3,
    top_k: int = 25,
) -> dict[str, np.ndarray]:
    n_mem = len(passes)
    if n_mem == 0:
        return _empty_proposals()
    if n_mem == 1:
        p = passes[0]
        if len(p["boxes"]) == 0:
            return _empty_proposals()
        keep = nms(torch.from_numpy(p["boxes"]), torch.from_numpy(p["scores"]), final_nms_iou)[:top_k].numpy()
        return {
            "boxes": p["boxes"][keep].astype(np.float32),
            "scores": p["scores"][keep].astype(np.float32),
            "logits": p["logits"][keep].astype(np.float32),
            "labels": p["labels"][keep].astype(np.int64),
        }

    b_all, s_all, p4_all, m_all = [], [], [], []
    for mi, d in enumerate(passes):
        if len(d["boxes"]) == 0:
            continue
        b_all.append(d["boxes"].astype(np.float32))
        s_all.append(d["scores"].astype(np.float32))
        p4_all.append(1.0 / (1.0 + np.exp(-np.clip(d["logits"].astype(np.float32), -20.0, 20.0))))
        m_all.append(np.full(len(d["boxes"]), mi, dtype=np.int32))
    if not b_all:
        return _empty_proposals()

    boxes = np.concatenate(b_all, axis=0)
    scores = np.concatenate(s_all, axis=0)
    p4 = np.concatenate(p4_all, axis=0)
    mems = np.concatenate(m_all, axis=0)
    order = np.argsort(-scores)
    boxes, scores, p4, mems = boxes[order], scores[order], p4[order], mems[order]

    clusters: list[list[int]] = []
    c_boxes: list[np.ndarray] = []
    c_mems: list[set[int]] = []
    for i in range(len(boxes)):
        if c_boxes:
            ious = box_iou(torch.from_numpy(boxes[i : i + 1]), torch.from_numpy(np.stack(c_boxes)))[0].numpy()
            best = int(ious.argmax())
            if ious[best] >= cluster_iou and int(mems[i]) not in c_mems[best]:
                clusters[best].append(i)
                c_mems[best].add(int(mems[i]))
                w = scores[clusters[best]]
                c_boxes[best] = (boxes[clusters[best]] * w[:, None]).sum(0) / max(float(w.sum()), 1e-6)
                continue
        clusters.append([i])
        c_boxes.append(boxes[i].copy())
        c_mems.append({int(mems[i])})

    out_b = np.stack(c_boxes).astype(np.float32)
    out_s = np.array([scores[c].sum() / n_mem for c in clusters], dtype=np.float32)
    out_p4 = np.stack([p4[c].sum(axis=0) / n_mem for c in clusters], axis=0).astype(np.float32)
    keep = nms(torch.from_numpy(out_b), torch.from_numpy(out_s), final_nms_iou)[:top_k].numpy()
    out_b = out_b[keep]
    out_s = out_s[keep]
    out_p4 = np.clip(out_p4[keep], LOGIT_EPS, 1.0 - LOGIT_EPS)
    out_l4 = np.log(out_p4 / (1.0 - out_p4)).astype(np.float32)
    return {
        "boxes": out_b,
        "scores": out_s,
        "logits": out_l4,
        "labels": out_p4.argmax(axis=1).astype(np.int64),
    }


def _empty_proposals(num_classes: int = 4) -> dict[str, np.ndarray]:
    return {
        "boxes": np.zeros((0, 4), dtype=np.float32),
        "scores": np.zeros((0,), dtype=np.float32),
        "logits": np.zeros((0, num_classes), dtype=np.float32),
        "labels": np.zeros((0,), dtype=np.int64),
    }


class Stage1TtaDataset(MammoDetectionDataset):
    def __init__(
        self,
        records: pd.DataFrame,
        image_root: str | Path,
        canvas_hw: tuple[int, int],
        input_mode: str,
        vflip: bool = False,
    ) -> None:
        super().__init__(records, str(image_root), canvas_hw, augment=False, input_mode=input_mode)
        self.vflip = vflip

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict]:
        record = self.records.iloc[idx]
        image = cv2.imread(str(self.image_root / record.study_id / f"{record.image_id}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {self.image_root / record.study_id / f'{record.image_id}.png'}")
        source_height, source_width = image.shape[:2]
        boxes = np.zeros((0, 4), dtype=np.float32)
        mirrored = record.laterality == "R"
        if mirrored:
            image, boxes = mirror_horizontally(image, boxes)
        image, _, scale = fit_to_canvas(image, boxes, self.canvas_hw)
        if self.vflip:
            # Flip before CLAHE/blur and bottom-padding to match training A.VerticalFlip geometry
            image = np.ascontiguousarray(image[::-1, :])
        resized_h = image.shape[0]
        image = pad_to_canvas(self.to_three_channels(image), self.canvas_hw)
        target = {
            "index": idx,
            "scale": scale,
            "mirrored": mirrored,
            "source_width": source_width,
            "source_height": source_height,
            "resized_h": resized_h,
        }
        return torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0), target


def _format_outputs(
    boxes_orig: np.ndarray,
    s1_scores: np.ndarray,
    s1_logits: torch.Tensor,
    s1_labels: np.ndarray,
    s2_obj: torch.Tensor,
    s2_cls: torch.Tensor,
    cfg: SotaConfig,
    stage1_weight: float,
    return_raw: bool = False,
) -> dict[str, dict[str, np.ndarray]]:
    if len(boxes_orig) == 0:
        empty_b = np.zeros((0, 4), dtype=np.float32)
        empty_s = np.zeros((0,), dtype=np.float32)
        empty_l = np.zeros((0,), dtype=np.int64)
        out: dict[str, dict[str, np.ndarray]] = {
            "agnostic": {"boxes": empty_b, "scores": empty_s, "labels": empty_l},
            "four_class": {"boxes": empty_b, "scores": empty_s, "labels": empty_l},
        }
        if return_raw:
            out["proposals"] = {
                **_empty_proposals(len(cfg.class_names)),
                "s2_obj": np.zeros((0,), dtype=np.float32),
                "s2_cls": np.zeros((0, len(cfg.class_names)), dtype=np.float32),
            }
        return out

    _, cls_p = fuse_predictions(
        s1_logits,
        s2_obj,
        s2_cls,
        stage1_weight=stage1_weight,
        cls_mode=cfg.cls_fusion_mode,
        cls_logit_weight=cfg.cls_logit_weight,
    )
    s1_s_clipped = np.clip(s1_scores.astype(np.float32), LOGIT_EPS, 1.0 - LOGIT_EPS)
    s1_agn_logit = torch.from_numpy(np.log(s1_s_clipped / (1.0 - s1_s_clipped)))
    agn_p = torch.sigmoid(stage1_weight * s1_agn_logit + (1.0 - stage1_weight) * s2_obj)

    boxes_t = torch.from_numpy(boxes_orig.astype(np.float32))
    keep_agn = nms(boxes_t, agn_p, cfg.proposal_nms_iou)
    agn_out = {
        "boxes": boxes_t[keep_agn].numpy(),
        "scores": agn_p[keep_agn].numpy(),
        "labels": s1_labels[keep_agn.numpy()].astype(np.int64),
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

    result: dict[str, dict[str, np.ndarray]] = {"agnostic": agn_out, "four_class": four_out}
    if return_raw:
        result["proposals"] = {
            "boxes": boxes_orig.astype(np.float32),
            "scores": s1_scores.astype(np.float32),
            "logits": s1_logits.numpy().astype(np.float32),
            "labels": s1_labels.astype(np.int64),
            "s2_obj": s2_obj.numpy().astype(np.float32),
            "s2_cls": s2_cls.numpy().astype(np.float32),
        }
    return result


class EnsembleSotaPipeline:
    def __init__(
        self,
        stage1_dirs: Sequence[Path | str],
        stage2_dirs: Sequence[Path | str],
        cfg: SotaConfig | None = None,
        device: str = "cuda",
        vflip_tta: bool = True,
        wbf_cluster_iou: float = 0.55,
        wbf_top_k: int = 25,
        stage1_models: Sequence[torch.nn.Module] | None = None,
        stage2_models: Sequence[torch.nn.Module] | None = None,
    ) -> None:
        self.cfg = cfg or SotaConfig()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.amp_dtype = getattr(torch, self.cfg.amp_dtype)
        self.vflip_tta = vflip_tta
        self.wbf_cluster_iou = wbf_cluster_iou
        self.wbf_top_k = wbf_top_k

        if stage1_models is not None:
            self.stage1_models = [m.to(self.device).eval() for m in stage1_models]
        else:
            if not stage1_dirs:
                raise ValueError("stage1_dirs must contain at least one checkpoint path")
            self.stage1_models = [
                AutoModelForObjectDetection.from_pretrained(Path(p)).to(self.device).eval() for p in stage1_dirs
            ]

        if stage2_models is not None:
            self.stage2_models = [m.to(self.device).eval() for m in stage2_models]
        else:
            if not stage2_dirs:
                raise ValueError("stage2_dirs must contain at least one checkpoint path")
            self.stage2_models = [load_stage2_checkpoint(p, self.cfg, self.device) for p in stage2_dirs]

        self.normalize = pixel_normalizer(
            DetectionConfig(model_name=self.cfg.stage1_model_name, input_mode=self.cfg.stage1_input_mode)
        )
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    @classmethod
    def from_five_fold(
        cls,
        results_root: Path | str = DEFAULT_RESULTS_ROOT,
        cfg: SotaConfig | None = None,
        device: str = "cuda",
        vflip_tta: bool = True,
        wbf_cluster_iou: float = 0.55,
        wbf_top_k: int = 25,
    ) -> "EnsembleSotaPipeline":
        s1_dirs, s2_dirs = default_five_fold_checkpoints(results_root)
        return cls(
            stage1_dirs=s1_dirs,
            stage2_dirs=s2_dirs,
            cfg=cfg,
            device=device,
            vflip_tta=vflip_tta,
            wbf_cluster_iou=wbf_cluster_iou,
            wbf_top_k=wbf_top_k,
        )

    def _preprocess_stage1(self, canon_gray: np.ndarray, vflip: bool = False) -> tuple[torch.Tensor, float, int]:
        resized, _, scale = fit_to_canvas(canon_gray, np.zeros((0, 4), dtype=np.float32), self.cfg.canvas_hw)
        if vflip:
            resized = np.ascontiguousarray(resized[::-1, :])
        resized_h = resized.shape[0]
        if self.cfg.stage1_input_mode == "grayscale_3x":
            three = np.repeat(resized[..., None], 3, axis=-1)
        else:
            three = np.stack([resized, self.clahe.apply(resized), cv2.GaussianBlur(resized, (5, 5), 1.0)], axis=-1)
        canvas = pad_to_canvas(three, self.cfg.canvas_hw)
        tensor = torch.from_numpy(canvas).permute(2, 0, 1).float().div_(255.0)[None]
        return self.normalize(tensor.to(self.device)), scale, resized_h

    @torch.inference_mode()
    def _stage1_canonical_proposals(self, canon_img: np.ndarray) -> dict[str, np.ndarray]:
        cfg = self.cfg
        h_nat, w_nat = float(canon_img.shape[0]), float(canon_img.shape[1])
        pix_orig, scale, _ = self._preprocess_stage1(canon_img, vflip=False)
        inputs: list[tuple[str, torch.Tensor, float]] = [("orig", pix_orig, 0.0)]
        if self.vflip_tta:
            pix_flip, _, resized_h = self._preprocess_stage1(canon_img, vflip=True)
            inputs.append(("vflip", pix_flip, float(resized_h)))

        passes: list[dict[str, np.ndarray]] = []
        for model in self.stage1_models:
            for pass_name, pixels, resized_h in inputs:
                det = extract_proposals_batch(
                    model, pixels, cfg.canvas_hw, cfg.proposal_nms_iou, cfg.proposals_top_k, self.amp_dtype
                )[0]
                kb = det["boxes_canvas"].numpy().astype(np.float32)
                if pass_name == "vflip":
                    kb = unflip_canvas_boxes_vertical(kb, resized_h)
                kb = kb / float(scale)
                kb[:, [0, 2]] = np.clip(kb[:, [0, 2]], 0.0, w_nat)
                kb[:, [1, 3]] = np.clip(kb[:, [1, 3]], 0.0, h_nat)
                passes.append({
                    "boxes": kb,
                    "logits": det["logits"].numpy().astype(np.float32),
                    "scores": det["scores"].numpy().astype(np.float32),
                    "labels": det["labels"].numpy().astype(np.int64),
                })

        top_k = cfg.proposals_top_k if len(passes) == 1 else self.wbf_top_k
        return wbf_fuse_passes(passes, cluster_iou=self.wbf_cluster_iou, final_nms_iou=cfg.proposal_nms_iou, top_k=top_k)

    @torch.inference_mode()
    def _score_stage2_crops(
        self,
        c_tight: torch.Tensor,
        c_wide: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        n_boxes = c_tight.shape[0]
        zo_sum = torch.zeros(n_boxes, dtype=torch.float32)
        zc_sum = torch.zeros((n_boxes, len(cfg.class_names)), dtype=torch.float32)

        for model in self.stage2_models:
            zo_parts, zc_parts = [], []
            for t_p, w_p in zip(c_tight.split(cfg.inference_crop_chunk), c_wide.split(cfg.inference_crop_chunk)):
                nb = t_p.shape[0]
                if self.vflip_tta:
                    t_in = torch.cat([t_p, torch.flip(t_p, dims=[2])], dim=0)
                    w_in = torch.cat([w_p, torch.flip(w_p, dims=[2])], dim=0)
                else:
                    t_in, w_in = t_p, w_p
                with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.device.type == "cuda"):
                    zo, zc = model(t_in, w_in)
                if self.vflip_tta:
                    zo = 0.5 * (zo[:nb].float() + zo[nb:].float())
                    zc = 0.5 * (zc[:nb].float() + zc[nb:].float())
                else:
                    zo, zc = zo.float(), zc.float()
                zo_parts.append(zo.cpu())
                zc_parts.append(zc.cpu())
            zo_sum += torch.cat(zo_parts, dim=0)
            zc_sum += torch.cat(zc_parts, dim=0)

        n_s2 = float(len(self.stage2_models))
        return zo_sum / n_s2, zc_sum / n_s2

    @torch.inference_mode()
    def predict_array(
        self,
        raw_gray: np.ndarray,
        laterality: str = "L",
        mm_per_px: float = 0.085,
        stage1_weight: float | None = None,
        return_raw: bool = False,
    ) -> dict[str, dict[str, np.ndarray]]:
        cfg = self.cfg
        w_s1 = cfg.stage1_fusion_weight if stage1_weight is None else stage1_weight
        canon_img, _ = canonicalize_image_and_boxes(raw_gray, np.zeros((0, 4), dtype=np.float32), laterality)
        width_orig = float(raw_gray.shape[1])

        fused = self._stage1_canonical_proposals(canon_img)
        boxes_can = fused["boxes"]
        if len(boxes_can) == 0:
            return _format_outputs(
                boxes_can, fused["scores"], torch.zeros((0, len(cfg.class_names))), fused["labels"],
                torch.zeros((0,)), torch.zeros((0, len(cfg.class_names))), cfg, w_s1, return_raw=return_raw,
            )

        c_tight, c_wide = cut_dual_native_crops(canon_img, boxes_can, mm_per_px, cfg, device=self.device)
        s2_obj, s2_cls = self._score_stage2_crops(c_tight, c_wide)

        boxes_out = boxes_can.copy()
        if laterality == "R":
            boxes_out[:, [0, 2]] = width_orig - boxes_can[:, [2, 0]]
        boxes_out[:, [0, 2]] = np.clip(boxes_out[:, [0, 2]], 0.0, width_orig)
        boxes_out[:, [1, 3]] = np.clip(boxes_out[:, [1, 3]], 0.0, float(raw_gray.shape[0]))

        return _format_outputs(
            boxes_out,
            fused["scores"],
            torch.from_numpy(fused["logits"]),
            fused["labels"],
            s2_obj,
            s2_cls,
            cfg,
            w_s1,
            return_raw=return_raw,
        )

    @torch.inference_mode()
    def predict(
        self,
        image_path: Path | str,
        laterality: str = "L",
        mm_per_px: float = 0.085,
        stage1_weight: float | None = None,
        return_raw: bool = False,
    ) -> dict[str, dict[str, np.ndarray]]:
        raw = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return self.predict_array(
            raw,
            laterality=laterality,
            mm_per_px=mm_per_px,
            stage1_weight=stage1_weight,
            return_raw=return_raw,
        )

    @torch.inference_mode()
    def predict_dataset(
        self,
        records: pd.DataFrame,
        spacing: dict[str, float] | None = None,
        image_root: Path | str | None = None,
        batch_size: int = 8,
        num_workers: int | None = None,
    ) -> dict[str, dict[str, np.ndarray]]:
        cfg = self.cfg
        root = Path(image_root or cfg.image_root)
        workers = cfg.num_workers if num_workers is None else num_workers
        spacing_map = spacing or {}

        pass_modes = ("orig", "vflip") if self.vflip_tta else ("orig",)
        loaders = {
            mode: DataLoader(
                Stage1TtaDataset(records, root, cfg.canvas_hw, cfg.stage1_input_mode, vflip=(mode == "vflip")),
                batch_size=batch_size,
                shuffle=False,
                num_workers=workers,
                pin_memory=self.device.type == "cuda",
                collate_fn=collate,
            )
            for mode in pass_modes
        }

        per_image_passes: dict[str, list[dict[str, np.ndarray]]] = {
            rec.image_id: [] for rec in records.itertuples(index=False)
        }
        for model in self.stage1_models:
            for mode in pass_modes:
                for images, targets in loaders[mode]:
                    pixels = self.normalize(images.to(self.device, non_blocking=True))
                    batch_out = extract_proposals_batch(
                        model, pixels, cfg.canvas_hw, cfg.proposal_nms_iou, cfg.proposals_top_k, self.amp_dtype
                    )
                    for target, det in zip(targets, batch_out):
                        rec = records.iloc[target["index"]]
                        kb = det["boxes_canvas"].numpy().astype(np.float32)
                        if mode == "vflip":
                            kb = unflip_canvas_boxes_vertical(kb, float(target["resized_h"]))
                        kb = kb / float(target["scale"])
                        sw, sh = float(target["source_width"]), float(target["source_height"])
                        if target["mirrored"]:
                            x1, x2 = kb[:, 0].copy(), kb[:, 2].copy()
                            kb[:, 0] = sw - x2
                            kb[:, 2] = sw - x1
                        kb[:, [0, 2]] = np.clip(kb[:, [0, 2]], 0.0, sw)
                        kb[:, [1, 3]] = np.clip(kb[:, [1, 3]], 0.0, sh)
                        per_image_passes[rec.image_id].append({
                            "boxes": kb,
                            "logits": det["logits"].numpy().astype(np.float32),
                            "scores": det["scores"].numpy().astype(np.float32),
                            "labels": det["labels"].numpy().astype(np.int64),
                        })

        top_k = cfg.proposals_top_k if len(self.stage1_models) * len(pass_modes) == 1 else self.wbf_top_k
        preds_by_img: dict[str, dict[str, np.ndarray]] = {}
        for rec in records.itertuples(index=False):
            fused = wbf_fuse_passes(
                per_image_passes[rec.image_id],
                cluster_iou=self.wbf_cluster_iou,
                final_nms_iou=cfg.proposal_nms_iou,
                top_k=top_k,
            )
            if len(fused["boxes"]) == 0:
                preds_by_img[rec.image_id] = {
                    **fused,
                    "s2_obj": np.zeros((0,), dtype=np.float32),
                    "s2_cls": np.zeros((0, len(cfg.class_names)), dtype=np.float32),
                }
                continue
            raw = cv2.imread(str(root / rec.study_id / f"{rec.image_id}.png"), cv2.IMREAD_GRAYSCALE)
            canon_img, boxes_can = canonicalize_image_and_boxes(raw, fused["boxes"], rec.laterality)
            mm = float(spacing_map.get(rec.image_id, 0.085))
            c_tight, c_wide = cut_dual_native_crops(canon_img, boxes_can, mm, cfg, device=self.device)
            s2_obj, s2_cls = self._score_stage2_crops(c_tight, c_wide)
            preds_by_img[rec.image_id] = {
                **fused,
                "s2_obj": s2_obj.numpy().astype(np.float32),
                "s2_cls": s2_cls.numpy().astype(np.float32),
            }
        return preds_by_img


class SingleImageSotaPipeline(EnsembleSotaPipeline):
    def __init__(
        self,
        stage1_dir: Path | str,
        stage2_dir: Path | str,
        cfg: SotaConfig | None = None,
        device: str = "cuda",
        vflip_tta: bool = False,
    ) -> None:
        cfg_use = cfg or SotaConfig()
        super().__init__(
            stage1_dirs=[stage1_dir],
            stage2_dirs=[stage2_dir],
            cfg=cfg_use,
            device=device,
            vflip_tta=vflip_tta,
            wbf_top_k=cfg_use.proposals_top_k,
        )
        self.stage1 = self.stage1_models[0]
        self.stage2 = self.stage2_models[0]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SOTA mammography ensemble + vflip TTA inference.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--laterality", choices=["L", "R"], default="L")
    parser.add_argument("--mm_per_px", type=float, default=0.085)
    parser.add_argument("--five_fold", action="store_true")
    parser.add_argument("--results_root", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument("--stage1_dirs", type=Path, nargs="+", default=None)
    parser.add_argument("--stage2_dirs", type=Path, nargs="+", default=None)
    parser.add_argument("--vflip_tta", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--stage1_weight", type=float, default=0.5)
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    if args.five_fold or (args.stage1_dirs is None and args.stage2_dirs is None):
        pipe = EnsembleSotaPipeline.from_five_fold(
            results_root=args.results_root,
            device=args.device,
            vflip_tta=args.vflip_tta,
        )
    else:
        if not args.stage1_dirs or not args.stage2_dirs:
            raise ValueError("Provide both --stage1_dirs and --stage2_dirs, or use --five_fold.")
        pipe = EnsembleSotaPipeline(
            stage1_dirs=args.stage1_dirs,
            stage2_dirs=args.stage2_dirs,
            device=args.device,
            vflip_tta=args.vflip_tta,
        )

    out = pipe.predict(
        args.image,
        laterality=args.laterality,
        mm_per_px=args.mm_per_px,
        stage1_weight=args.stage1_weight,
    )
    names = pipe.cfg.class_names
    agn = out["agnostic"]
    print(f"Image: {args.image} | models={len(pipe.stage1_models)}xS1 + {len(pipe.stage2_models)}xS2 | vflip_tta={pipe.vflip_tta}")
    print(f"Top-{min(args.top_k, len(agn['scores']))} class-agnostic detections:")
    for i in range(min(args.top_k, len(agn["scores"]))):
        b = agn["boxes"][i]
        print(f"  [{i+1:2d}] score={agn['scores'][i]:.4f} label={names[int(agn['labels'][i])]:24s} box=[{b[0]:.1f}, {b[1]:.1f}, {b[2]:.1f}, {b[3]:.1f}]")


if __name__ == "__main__":
    main()
