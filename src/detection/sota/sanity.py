from __future__ import annotations

import shutil
from pathlib import Path

from types import SimpleNamespace

import numpy as np
import torch

from src.detection.data import fit_to_canvas, mirror_horizontally
from src.detection.sota.config import SotaConfig
from src.detection.sota.data import (
    assign_roi_targets,
    canonicalize_image_and_boxes,
    cut_dual_native_crops,
    sync_augment_crops,
)
from src.detection.sota.inference import (
    EnsembleSotaPipeline,
    unflip_canvas_boxes_vertical,
    wbf_fuse_passes,
)
from src.detection.sota.model import DualContextStage2, build_stage2_optimizer, fuse_predictions

SANITY_TMP = Path(".scratch/sota_sanity_check")


def check_mirror_roundtrip() -> None:
    img = np.arange(200 * 100, dtype=np.uint8).reshape(200, 100)
    boxes = np.array([[10.0, 20.0, 40.0, 80.0], [55.0, 10.0, 90.0, 60.0]], dtype=np.float32)
    m_img, m_boxes = canonicalize_image_and_boxes(img, boxes, "R")
    r_img, r_boxes = canonicalize_image_and_boxes(m_img, m_boxes, "R")
    assert np.array_equal(img, r_img)
    assert np.allclose(boxes, r_boxes, atol=1e-5)
    print("  [PASS] canonical mirror round-trip", flush=True)


def check_multilabel_and_birads_masking() -> None:
    gt_b = np.array([[100.0, 100.0, 200.0, 200.0], [100.0, 100.0, 200.0, 200.0]], dtype=np.float32)
    gt_l = np.array([0, 1], dtype=np.int64)
    rois = np.array([
        [102.0, 98.0, 198.0, 202.0],   # IoU > 0.5 -> multi-label [1, 1, 0, 0]
        [125.0, 125.0, 225.0, 225.0],  # IoU = 0.391 -> ignored (-1)
        [300.0, 300.0, 400.0, 400.0],  # IoU = 0 -> neg (0)
    ], dtype=np.float32)
    y_obj, y_cls, obj_w = assign_roi_targets(rois, gt_b, gt_l, num_classes=4)
    assert y_obj.tolist() == [1.0, -1.0, 0.0]
    assert y_cls[0].tolist() == [1.0, 1.0, 0.0, 0.0]
    assert obj_w.tolist() == [1.0, 1.0, 1.0]

    # Normal image BI-RADS weights & ambiguous BI-RADS 3-5 masking
    empty_b = np.zeros((0, 4), dtype=np.float32)
    empty_l = np.zeros((0,), dtype=np.int64)
    _, _, w_b1 = assign_roi_targets(rois, empty_b, empty_l, 4, image_birads="BI-RADS 1", birads2_obj_weight=1.5)
    _, _, w_b2 = assign_roi_targets(rois, empty_b, empty_l, 4, image_birads="BI-RADS 2", birads2_obj_weight=1.5)
    _, _, w_b4 = assign_roi_targets(rois, empty_b, empty_l, 4, image_birads="BI-RADS 4", birads2_obj_weight=1.5)
    assert np.allclose(w_b1, 1.0) and np.allclose(w_b2, 1.5) and np.allclose(w_b4, 0.0)
    print("  [PASS] multi-label ROI targets + BI-RADS-2 weighting + ambiguous B3-5 masking", flush=True)


def check_dual_crops_and_sync_aug() -> None:
    cfg = SotaConfig(crop_size=128)
    img = np.random.randint(0, 255, size=(600, 400), dtype=np.uint8)
    boxes = np.array([[100.0, 150.0, 200.0, 250.0], [220.0, 300.0, 280.0, 360.0]], dtype=np.float32)
    t, w = cut_dual_native_crops(img, boxes, 0.085, cfg)
    assert t.shape == (2, 1, 128, 128) and w.shape == (2, 1, 128, 128)
    assert 0.0 <= float(t.min()) and float(t.max()) <= 1.0
    t_aug, w_aug = sync_augment_crops(t, w, np.random.default_rng(3407))
    assert t_aug.shape == t.shape and w_aug.shape == w.shape
    assert torch.isfinite(t_aug).all() and torch.isfinite(w_aug).all()
    print("  [PASS] dual-context native RoIAlign crops + synchronized augmentations", flush=True)


def check_model_guards_forward_and_roundtrip() -> None:
    # Guard against grad_checkpointing=True + trainable BN
    raised = False
    try:
        DualContextStage2(num_classes=4, weights_path=None, grad_checkpointing=True, freeze_bn=False)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError for grad_checkpointing=True with freeze_bn=False"

    model = DualContextStage2(num_classes=4, weights_path=None, drop_path_rate=0.2, dropout=0.3, grad_checkpointing=True, freeze_bn=True)
    opt = build_stage2_optimizer(model, lr=1e-4, backbone_lr_mult=0.25, weight_decay=0.01)
    assert len(opt.param_groups) == 4
    assert abs(opt.param_groups[0]["lr"] - 2.5e-5) < 1e-10
    assert abs(opt.param_groups[2]["lr"] - 1e-4) < 1e-10

    x_t = torch.rand(2, 1, 128, 128)
    x_w = torch.rand(2, 1, 128, 128)
    zo, zc = model(x_t, x_w)
    assert zo.shape == (2,) and zc.shape == (2, 4)
    loss = zo.pow(2).mean() + zc.pow(2).mean()
    loss.backward()
    assert model.head_obj.weight.grad is not None and torch.isfinite(model.head_obj.weight.grad).all()
    assert model.head_cls.weight.grad is not None and torch.isfinite(model.head_cls.weight.grad).all()

    # Check fusion modes
    s1_l = torch.randn(2, 4)
    for mode in ("logit", "blend", "s2only"):
        agn, cls = fuse_predictions(s1_l, zo.detach(), zc.detach(), stage1_weight=0.5, cls_mode=mode)
        assert agn.shape == (2,) and cls.shape == (2, 4)
        assert (agn >= 0).all() and (agn <= 1).all() and (cls >= 0).all() and (cls <= 1).all()

    # Save / load pretrained round-trip inside .scratch
    SANITY_TMP.mkdir(parents=True, exist_ok=True)
    try:
        model.eval()
        with torch.inference_mode():
            zo1, zc1 = model(x_t, x_w)
        model.save_pretrained(SANITY_TMP, SotaConfig())
        loaded = DualContextStage2.from_pretrained(SANITY_TMP).eval()
        with torch.inference_mode():
            zo2, zc2 = loaded(x_t, x_w)
        assert torch.allclose(zo1, zo2, atol=1e-5) and torch.allclose(zc1, zc2, atol=1e-5)
    finally:
        shutil.rmtree(SANITY_TMP, ignore_errors=True)
    print("  [PASS] DualContextStage2 BN guard, LR audit, fwd/bwd, fusion, save/load round-trip", flush=True)


def check_vflip_tta_and_wbf_ensemble() -> None:
    for lat, (sh, sw) in [("L", (2800, 1200)), ("R", (1800, 1400))]:
        gt = np.array([[220.0, 410.0, 510.0, 740.0]], dtype=np.float32)
        img = np.zeros((sh, sw), dtype=np.uint8)
        b = gt.copy()
        if lat == "R":
            img, b = mirror_horizontally(img, b)
        resized, b_res, scale = fit_to_canvas(img, b, (2048, 1024))
        rh = float(resized.shape[0])
        b_flip = unflip_canvas_boxes_vertical(b_res, rh)
        kb = unflip_canvas_boxes_vertical(b_flip, rh) / float(scale)
        if lat == "R":
            x1, x2 = kb[:, 0].copy(), kb[:, 2].copy()
            kb[:, 0], kb[:, 2] = float(sw) - x2, float(sw) - x1
        assert float(np.abs(kb - gt).max()) < 1e-4

    p1 = {
        "boxes": np.array([[100.0, 100.0, 200.0, 200.0], [400.0, 400.0, 460.0, 460.0]], dtype=np.float32),
        "scores": np.array([0.8, 0.4], dtype=np.float32),
        "logits": np.array([[1.386, -2.0, -2.0, -2.0], [-2.0, -0.405, -2.0, -2.0]], dtype=np.float32),
        "labels": np.array([0, 1], dtype=np.int64),
    }
    p2 = {
        "boxes": np.array([[104.0, 98.0, 202.0, 202.0]], dtype=np.float32),
        "scores": np.array([0.6], dtype=np.float32),
        "logits": np.array([[0.405, -2.0, -2.0, -2.0]], dtype=np.float32),
        "labels": np.array([0], dtype=np.int64),
    }
    fused = wbf_fuse_passes([p1, p2], cluster_iou=0.55, final_nms_iou=0.3, top_k=10)
    assert len(fused["boxes"]) == 2
    assert abs(float(fused["scores"][0]) - 0.7) < 1e-5
    assert abs(float(fused["scores"][1]) - 0.2) < 1e-5
    assert int(fused["labels"][0]) == 0
    assert len(wbf_fuse_passes([])["boxes"]) == 0

    class _DummyStage1(torch.nn.Module):
        def forward(self, pixel_values: torch.Tensor):
            bsz = pixel_values.shape[0]
            logits = torch.full((bsz, 3, 4), -2.0, device=pixel_values.device)
            logits[:, 0, 0] = 1.2
            logits[:, 1, 1] = 0.5
            boxes = torch.tensor(
                [[0.30, 0.30, 0.12, 0.08], [0.60, 0.55, 0.10, 0.08], [0.45, 0.70, 0.08, 0.06]],
                device=pixel_values.device,
            ).unsqueeze(0).expand(bsz, -1, -1)
            return SimpleNamespace(logits=logits, pred_boxes=boxes)

    class _DummyStage2(torch.nn.Module):
        def forward(self, c_tight: torch.Tensor, c_wide: torch.Tensor):
            n = c_tight.shape[0]
            return torch.full((n,), 0.4, device=c_tight.device), torch.zeros((n, 4), device=c_tight.device)

    cfg = SotaConfig(crop_size=64, canvas_height=256, canvas_width=128)
    raw = np.random.randint(0, 255, size=(240, 140), dtype=np.uint8)
    for use_tta in (False, True):
        pipe = EnsembleSotaPipeline(
            stage1_dirs=[],
            stage2_dirs=[],
            cfg=cfg,
            device="cpu",
            vflip_tta=use_tta,
            stage1_models=[_DummyStage1(), _DummyStage1()],
            stage2_models=[_DummyStage2(), _DummyStage2()],
        )
        for lat in ("L", "R"):
            res = pipe.predict_array(raw, laterality=lat, return_raw=True)
            assert set(res.keys()) == {"agnostic", "four_class", "proposals"}
            assert len(res["agnostic"]["boxes"]) > 0
            b = res["agnostic"]["boxes"]
            assert (b[:, 0] >= 0).all() and (b[:, 2] <= raw.shape[1]).all()
            assert (b[:, 1] >= 0).all() and (b[:, 3] <= raw.shape[0]).all()
            assert (res["agnostic"]["scores"] >= 0).all() and (res["agnostic"]["scores"] <= 1).all()
    print("  [PASS] pre-pad vflip TTA geometry, WBF fusion, and EnsembleSotaPipeline", flush=True)


def main() -> None:
    print("Running src.detection.sota sanity suite...", flush=True)
    check_mirror_roundtrip()
    check_multilabel_and_birads_masking()
    check_dual_crops_and_sync_aug()
    check_model_guards_forward_and_roundtrip()
    check_vflip_tta_and_wbf_ensemble()
    print("ALL SOTA SANITY CHECKS PASSED.", flush=True)


if __name__ == "__main__":
    main()
