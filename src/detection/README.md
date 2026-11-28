# VinDr-Mammo Lesion Detection — Research Summary

What the 2022–2026 literature says about detecting lesions on VinDr-Mammo, for images that are
already cropped to the breast with YOLOv8 (tall, narrow images).

Files in this folder:

| File | What it is |
|---|---|
| [VinDrMammo_Detection_Top20_Papers.xlsx](VinDrMammo_Detection_Top20_Papers.xlsx) | 20 papers in priority order: IEEE reference, one-line summary, PDF link |
| [ForbiddenZone_Prior_Detection_Brainstorm.pdf](ForbiddenZone_Prior_Detection_Brainstorm.pdf) | How to use the forbidden-zone prior in detection and other tasks |
| [Slide deck (claude.ai)](https://claude.ai/artifact/Q3u22CV9BgD8KytypsMMnH) | 5-slide summary (private until shared) |

> Numbers below are the authors' own results unless marked as computed here. The hyperparameter
> recipe is a starting point pulled from several papers, not a tuned result.

---

## 1. The dataset in numbers

Computed from `metadata_16_07_26/finding_annotations.csv`:

- 20,000 images, but only **1,768 (8.8%) have any box** (2,254 boxes in total).
- **1.27 boxes per positive image**: a sparse, few-object problem, very unlike COCO (~7.7 objects per image).
- Median mass / calcification box is **~200 px** at native resolution (~3500 × 2800).
- 174 boxes carry two labels (e.g. mass + calcification).

What this means: most images are negative, objects are small relative to the image, and false
positives on normal images decide clinical usefulness.

## 2. Which lesions to detect

| Finding | Train | Test | Decision |
|---|---:|---:|---|
| Mass | 989 | 237 | **Detect** |
| Suspicious calcification | 428 | 115 | **Detect** |
| Focal asymmetry + asymmetry | 293 | 73 | Detect (merge into one class) |
| Architectural distortion | 95 | 24 | Detect |
| Global asymmetry | 20 | 6 | Image-level head |
| Skin thickening / skin retraction / nipple retraction | 90 | 22 | Image-level head |
| Suspicious lymph node | 46 | 11 | Image-level head |

- **Start with mass + calcification.** Every benchmark reports these two, so your numbers are comparable.
- Then a 4-class model (+ asymmetry, + architectural distortion).
- Use **sigmoid (multi-label) class heads**, not softmax, because some boxes have two labels.
- Asymmetries are defined by comparing with the other breast, so bilateral input helps them.

## 3. Preprocessing (breast crop already done)

1. Read DICOM → apply VOI LUT / windowing; invert `MONOCHROME1`.
2. Per-image percentile clipping (0.5–99.5) then normalise to [0, 1]. Keep 16-bit precision as long as possible.
3. **Flip every breast to face the same side** and flip the boxes with it.
4. **Keep the aspect ratio.** Resize the long side to 2048–3072 px and pad the width. Never squash a tall crop into a square.
   - M&M used a 2560 px short side (long side ≤ 3328).
   - At 640 px, a 200 px calcification cluster becomes ~36 px, and YOLOv12 scored mAP50 **0.014** on calcifications (Abdikenov et al. 2025).
5. **3-channel input** for ImageNet or mammography backbones: raw, CLAHE (clip 2.0, 8×8 tiles), lightly smoothed.
   CLAHE + breast cropping raised VinDr mAP50 from 0.438 → 0.590 in Abdikenov et al.
6. For calcifications: train and infer on **1024–1536 px tiles with overlap** (SAHI), or use full resolution.

## 4. Augmentations

| Use | Avoid (or turn off early) |
|---|---|
| Horizontal / vertical flip | Mosaic, MixUp (break breast anatomy) |
| Rotation ±10–15° | Hue / colour jitter |
| Scale 0.8–1.2 | Strong elastic warps (destroy calcification texture) |
| Random crops that keep lesions inside | Heavy blur |
| Gamma / brightness / contrast | |
| Mild Gaussian noise and blur | |

Advanced:
- **Lesion copy-paste** inside the breast mask.
- **Diffusion inpainting** of synthetic lesions: RadiomicsFill-Mammo (trained on VinDr, improves mass detection), MAM-E.
- **Tissue-aware crops** that stay inside breast tissue (MammoDINO).

## 5. Best detection models

VinDr-Mammo mAP50 as reported by Bhat et al. (Exemplar Med-DETR, MICCAI 2025), mean of 5 runs:

| Detector | Mass | Calcification |
|---|---:|---:|
| YOLOv3 | 0.52 | 0.11 |
| Faster R-CNN | 0.54 | 0.22 |
| RetinaNet | 0.58 | 0.43 |
| Mammo-CLIP | 0.58 | 0.35 |
| Grounding DINO (baseline) | 0.48 | 0.45 |
| **Exemplar Med-DETR** | **0.70** | **0.55** |

Other reference points:
- **TransReg** (CC–MLO cross-transformer on Faster R-CNN): 79.7% recall at 0.5 FP/image on VinDr.
- **M&M** (Sparse R-CNN + multi-view + MIL): 87.7% recall at 0.1 FP/image on OPTIMAM. With negative
  images included, dense detectors lost 23–27 AP points; M&M lost 3.5.

**Recommended choice**

| Purpose | Model |
|---|---|
| Main model | **Co-DINO / DINO** (MMDetection), or **Sparse R-CNN** |
| Fast experiments | **RT-DETR** (Ultralytics, NMS-free, drop-in for YOLOv8) |
| State of the art to reproduce | Exemplar Med-DETR (Grounding DINO + Swin, exemplar features, hard-negative stages) |

Why DETR-style or sparse detectors: there are only 1–2 objects per image, so a small set of learned
queries with one-to-one matching gives fewer false positives than dense anchors + NMS.

## 6. Hyperparameters, optimizer, batch size

### Starting recipe (synthesised from the papers)

| Setting | Value |
|---|---|
| Optimizer | **AdamW** |
| Learning rate | **1e-4** for heads; **backbone × 0.1** (1e-5) |
| Weight decay | 1e-4 (DETR family) or 0.05 (Swin / ConvNeXt backbones) |
| Warm-up | ~1,000 iterations, linear |
| Schedule | Cosine, or step decay ×0.1 at ~75% and ~90% of training |
| Epochs | 36–50 (DETR family); up to 100 with early stopping for YOLO |
| Batch size | **8–16 images** (use gradient accumulation at high resolution) |
| Gradient clipping | 0.1 (max norm, DETR family) |
| Precision | AMP (bf16 / fp16) |
| Weight averaging | Model EMA |
| Image sampling | **1 : 1 positive : negative images** per batch |
| Losses | Focal or varifocal (class) + GIoU + L1 (box) |
| Backbone init | Mammography weights (Mammo-CLIP EfficientNet-B5, MammoDINO / VersaMammo) rather than ImageNet |

### What specific papers used

| Paper | Optimizer | LR | Weight decay | Batch | Schedule | Input |
|---|---|---|---|---|---|---|
| M&M (MICCAI 2023) | AdamW | 5e-5 | 1e-4 | 16 breasts (32 images) | 9k iters, ×0.1 at 6,750 and 8,250 | 2560 px short side; flip + rotation |
| Exemplar Med-DETR (MICCAI 2025) | not stated | 8e-4 | not stated | not stated | linear (MMDetection) | full-res DICOM; frozen Swin backbone |
| Abdikenov et al. (J. Imaging 2025, YOLOv8–v12) | AdamW (β 0.9/0.999) | 1e-4 | 1e-4 | 4 | cosine, ≤100 epochs, early stop 10 | 640 px; CLAHE + crop |

### Evaluation

- Report **FROC: recall at 0.1 / 0.25 / 0.5 / 1 FP per image**, plus mAP50.
- Image-level AUC from the highest box score.
- Use the official VinDr split, patient-level; run 3 seeds and give bootstrap confidence intervals.

## 7. Newer training methods

| Method | Idea | Papers |
|---|---|---|
| Hard-negative curriculum | Add normal tissue and the model's top false positives as background in later stages | Exemplar Med-DETR |
| Multi-view fusion | CC ↔ MLO cross-attention | M&M, TransReg |
| Multiple-instance learning (MIL) | Learn from images without boxes; breast-level predictions | M&M |
| Bilateral comparison | Attention to the other breast; key for asymmetries | DisAsymNet |
| Semi / weak supervision | Mean-teacher pseudo-boxes on images with only labels | BRAIxDet |
| Domain adaptation | Masked-feature student–teacher + pseudo-label filtering for new vendors/sites | D-MASTER |
| Mammography foundation models | Self-supervised or image–text pretrained backbones | MammoDINO, Mammo-CLIP, VersaMammo, Mammo-FM |
| Synthetic lesions | Diffusion inpainting for rare classes | RadiomicsFill-Mammo, MAM-E |
| Tiling for small objects | Sliced training + inference, merged predictions | SAHI |

## 8. Clinical applications

- **MASAI** randomised trial (Lancet Oncol. 2023): AI triage + region marks → **44% lower reading
  workload**, 6.1 vs 5.1 cancers per 1,000.
- **PRAIM** real-world study (Nat. Med. 2025, 463,094 women): cancer detection **6.7 vs 5.7 per 1,000**
  with no increase in recall.
- Takeaway: what matters clinically is **high sensitivity at low false positives per image**, and marks
  that a radiologist can check, not mAP alone.

## 9. Suggested roadmap

1. High-resolution DINO / Co-DINO (or RT-DETR) baseline on mass + calcification, negatives included.
2. Swap in a mammography-pretrained backbone.
3. Add hard-negative training stages.
4. Add CC–MLO and bilateral fusion.
5. Semi-supervised pseudo-labels on BI-RADS-only images or CMMD.
6. Add the forbidden-zone prior. Start with a per-zone error analysis of the baseline, then
   anatomical coordinate channels / positional encoding and zone-weighted loss
   (see the [brainstorm PDF](ForbiddenZone_Prior_Detection_Brainstorm.pdf)).

## 10. Key references

Full IEEE references and PDF links for all 20 papers are in the Excel file. Most important:

1. S. Bhat et al., "Exemplar Med-DETR: Toward generalized and robust lesion detection in mammogram images and beyond," MICCAI 2025. https://arxiv.org/pdf/2507.19621
2. Y. N. T. Vu et al., "M&M: Tackling false positives in mammography with a multi-view and multi-instance learning sparse detector," MICCAI 2023. https://arxiv.org/pdf/2308.06420
3. H. T. Nguyen et al., "VinDr-Mammo: A large-scale benchmark dataset for computer-aided diagnosis in full-field digital mammography," Sci. Data, 2023. https://arxiv.org/pdf/2203.11205
4. H. Zhang et al., "DINO: DETR with improved denoising anchor boxes for end-to-end object detection," ICLR 2023. https://arxiv.org/pdf/2203.03605
5. Z. Zong et al., "DETRs with collaborative hybrid assignments training," ICCV 2023. https://arxiv.org/pdf/2211.12860
6. Y. Zhao et al., "DETRs beat YOLOs on real-time object detection," CVPR 2024. https://arxiv.org/pdf/2304.08069
7. B. Abdikenov et al., "Enhancing breast lesion detection in mammograms via transfer learning," J. Imaging, 2025. https://www.mdpi.com/2313-433X/11/9/314/pdf
8. F. C. Akyon et al., "Slicing aided hyper inference and fine-tuning for small object detection," ICIP 2022. https://arxiv.org/pdf/2202.06934
