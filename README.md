# VinDr-Mammo: False-Negative Reduction in Mammography Detection

Research repository investigating **false-negative (FN) reduction at clinically constrained false-alarm budgets (`0.5` and `1.0 FP/image`)** on the full 20,000-image **VinDr-Mammo** screening benchmark, incorporating anatomical **Tabár Forbidden Zones**, **native-resolution second-look re-scoring**, and **probabilistic CC–MLO cross-view modeling**.

---

## Key Results (5-Fold Study-Grouped OOF, 16,000 Images / 1,680 Lesions)

All development evaluations use **5-fold study-grouped cross-validation** on the 16,000-image training split (normals included), **class-agnostic NMS (`IoU = 0.3`)**, and the **centre-in-box hit rule** (M&M protocol), with the official 4,000-image test split kept locked for final confirmation.

| Track | Method | Inference Views | Sens @ 0.5 FP/img | Sens @ 1.0 FP/img | Δ vs Baseline (@0.5 / @1.0) |
|---|---|---:|---:|---:|---:|
| Baseline | RetinaNet R50-FPN v2 (COCO, 2048×1024) | 1 view | 0.670 | 0.753 | — |
| **Track 1** | **Second Look `s2e5`** (native-res 384 px Mammo-CLIP B5 ROI scorer, frozen ep 5) | 1 view | 0.706 | 0.794 | **+3.6 / +4.1 pts** *(p ≤ 5e-4)* |
| **Track 1** | Second Look `s2e5` + tuned logit fusion (`w = 0.7`) | 1 view | 0.721 | 0.808 | **+5.1 / +5.5 pts** |
| **Track 1 (Best 1-View)** | Second Look `s2e5` (`w = 0.7`) + vertical-flip TTA (WBF) | 1 view | **0.735** | **0.818** | **+6.5 / +6.5 pts** |
| **Track 2 (Best 2-View)** | Track 1 + **Cross-View Rule B** (1-to-1 CC↔MLO Student-t + appearance matching) | 2 views | **0.760** | **0.830** | **+9.0 / +7.7 pts** |

- **Untouched-fold confirmation of `s2e5` (folds 1–4, 1,355 lesions):** `+4.35 pts @0.5` *(p = 2e-4)* and `+3.84 pts @1.0` *(p = 4e-4)*.
- **Class-agnostic AP50 (5-fold mean):** rises from `0.284` (baseline) to **`0.337`** (+5.3 pts), and centre-hit AP from `0.381` to **`0.433`**.

---

## 1. Dataset, Preprocessing & Multi-Detector Benchmark

- **Dataset:** VinDr-Mammo (5,000 exams / 20,000 mammograms: 16,000 train, 4,000 official test). Only **8.8%** of images contain a lesion (`1,680` primary 4-class findings in train: **Mass**, **Suspicious Calcification**, **Asymmetry / Focal Asymmetry**, **Architectural Distortion**).
- **Preprocessing:** YOLOv8 breast ROI cropping (retaining median 30% of pixels → ~1.9× finer effective resolution, `~0.11 mm/px`), canonical right-breast mirroring, aspect-preserving fit to a `2048 × 1024` canvas, 3-channel encoding (`raw`, `CLAHE`, `GaussianBlur`), and `1:1` positive-to-negative balanced sampling per epoch.
- **Class-Agnostic NMS Finding:** Standard per-class NMS keeps duplicate boxes of different classes on the same lesion (consuming `~0.24 FP/image` under class-agnostic FROC). Applying class-agnostic NMS (`IoU = 0.3`) is a baseline fairness correction (`+7.4 / +8.0 pts` FROC on baseline RetinaNet) applied identically to all arms.

### Official-Split Architecture Benchmark (4,000 Test Images, 353 Lesion Images)

| Detector | Mass AP50 *(pos-only)* | Calc AP50 *(pos-only)* | Asym AP50 *(pos-only)* | AD AP50 *(pos-only)* | Class-Agnostic FROC @ 0.5 | Class-Agnostic FROC @ 1.0 | Image AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RT-DETRv2 (R50vd)** | 0.552 | 0.494 | **0.161** | **0.148** | **0.671** | 0.735 | 0.842 |
| **D-FINE-L** | **0.561** | 0.490 | 0.132 | 0.069 | 0.608 | **0.738** | 0.830 |
| **RetinaNet R50-FPN v2** | 0.460 | **0.501** | 0.083 | 0.008 | 0.664 | 0.735 | **0.858** |
| **Faster R-CNN R50-FPN v2** | 0.454 | 0.435 | 0.149 | 0.113 | 0.650 | 0.733 | 0.836 |
| **MedROV (YOLO-World + BiomedCLIP)** | 0.446 | 0.243 | 0.071 | 0.015 | 0.619 | 0.676 | 0.821 |
| **YOLO11-L** | 0.430 | 0.176 | 0.038 | 0.005 | 0.574 | 0.671 | 0.813 |

<p align="center">
  <img src="assets/figures/detection_examples.png" alt="Multi-class mammography detection examples" width="96%"/>
  <br/>
  <em>Sample 4-class predictions (Mass, Calcification, Asymmetry, Architectural Distortion, co-occurring Calc+Mass, and Normal breast).</em>
</p>

---

## 2. Tabár's Forbidden Zones: Segmentation, Hidden Stratification & Zone Priors

Radiologists historically miss cancers disproportionately in Tabár's anatomical **"forbidden zones"**: **retroareolar** (behind the nipple), **no-man's land** (retroglandular CC), **milky way** (retroglandular / axillary tail MLO), and **medial / inner half** (CC).

### Automated Zone Segmentation (`n = 322` Expert-Annotated Masks)
- **Dataset:** 322 lesion mammograms (206 CC, 116 MLO; 850 zone outlines drawn by a breast radiologist).
- **Models (5-fold CV):** **nnU-Net ResEnc-L** achieves **`0.824 ± 0.014`** mean Dice across zones (`0.865` inner half, `0.858` no-man's land, `0.805` milky way, `0.769` retroareolar); **SegFormer-B5** reaches **`0.840`** mean Dice (inter-model zone agreement $\kappa = 0.87$).
- **Geometric Zone Model (`zone_decision.py`):** A lightweight landmark-based model achieves `86–97%` pixel agreement with nnU-Net and scales to all 20,000 images (including normals).

<p align="center">
  <img src="assets/figures/forbidden_zones_predictions.png" alt="Tabar forbidden zone segmentation predictions" width="96%"/>
  <br/>
  <em>5-fold nnU-Net ResEnc-L forbidden-zone segmentations overlaid on CC and MLO mammograms with radiologist finding boxes.</em>
</p>

<p align="center">
  <img src="assets/figures/forbidden_zones_dice.png" alt="Per-fold validation Dice by forbidden zone" width="76%"/>
  <br/>
  <em>5-fold cross-validation Dice across the four anatomical forbidden zones (n = 322).</em>
</p>

### Key Scientific Findings on Forbidden Zones
1. **Hidden-Stratification Audit (`dissect.py`, study-clustered GEE over 1,680 OOF lesions):**
   - Crude deficits in **no-man's land** and **milky way** are largely explained by **lesion size** (41–44% small lesions vs 31% in background; size/type/density-adjusted OR `0.84–0.98`, n.s.).
   - Only the **retroareolar zone** (`n = 42`) exhibits a genuine adjusted detection deficit (**OR `0.46 [0.22, 0.97]` @0.5 FP**, **OR `0.50 [0.25, 1.01]` @1.0 FP**), which persists even after second-look re-scoring (**OR `0.43 [0.20, 0.94]` @1.0 FP**).
2. **Training-Time Zone Priors Do Not Beat the Baseline:**
   - Both **zone-weighted loss** (retroareolar ×3, other forbidden zones ×2) and an **auxiliary P3 zone-segmentation head** (which learns zones accurately, CE `0.07`) yield null/slightly negative results on OOF and on a one-time confirmation on the 4,000-image official test set (`0.818` baseline vs `0.799` zone loss / `0.794` zone head @1 FP).
   - **Why:** Anatomy is already encoded in the pixels; 88% of baseline misses already have a candidate box (ranking problem), and ~83% of false alarms sit on normal images.
3. **Clinical Decision Rule (Utility vs Belief):**
   - Applying a nested-CV **cost-sensitive retroareolar logit offset (`+0.5`)** stably lifts baseline retroareolar sensitivity from `0.619` to **`0.738`** (`+5/-0` of 42 lesions) at only `-0.2 pts` overall sensitivity (`0.753 → 0.751`).

<p align="center">
  <img src="assets/figures/forbidden_zones_detection_examples.png" alt="Detector predictions overlaid on forbidden zones" width="94%"/>
  <br/>
  <em>Official test-set detections overlaid on forbidden-zone masks across retroareolar, milky way, no-man's land, and medial half.</em>
</p>

---

## 3. Native-Resolution Second Look (`s2e5`) & False-Negative Rescue

Error dissection revealed that **88% of baseline misses (`367 / 415` @1 FP) already have a candidate box centred on the lesion** — only `2.9%` (`48`) lack any candidate. Thus false-negative reduction is overwhelmingly a **candidate ranking** problem.

### Architecture (`src/detection/second_look/`)
- **Stage 1:** RetinaNet R50-FPN v2 on the `2048 × 1024` canvas generates class-agnostic proposals (`NMS IoU = 0.3`).
- **Stage 2:** An in-place **Mammo-CLIP EfficientNet-B5** ROI classifier (verified **UPMC-only** pretraining — zero VinDr overlap) extracts `384 × 384` crops via GPU `RoIAlign` directly from the **native-resolution breast image** (`2×` box context, `≥ 10 mm`).
- **Key Lesson — Memorization & Early Freeze:** Training Stage 2 for 40 epochs on ~1.1k positive images causes severe crop memorization (`train BCE 0.013`, null val gain). Training Stage 2 for **5 epochs (`s2e5`)** with Faster R-CNN-style jittered + hard-negative sampling and then freezing it prevents memorization (`BCE 0.116`) and delivers a consistent **`+3.6 / +4.1 pt`** pooled 5-fold gain over baseline (`+4.35 / +3.84 pts` on untouched folds 1–4).
- **Ensembling & TTA:** Tuning the stage-1/stage-2 logit mix (`w = 0.7`) adds `+1.4 pts`, and vertical-flip TTA (WBF) brings single-image sensitivity to **`0.735 / 0.818`**.

<p align="center">
  <img src="assets/figures/fn_reduction_summary.png" alt="IoU and logit confidence margin comparison" width="96%"/>
  <br/>
  <em>Pooled 5-fold comparison (@1 FP/img): box localization IoU stays tightly preserved (median 0.71, 75% ≥ 0.5) while logit confidence margins above cutoff expand sharply.</em>
</p>

<p align="center">
  <img src="assets/figures/fn_rescue_example.png" alt="Example of a rescued small chest-wall mass" width="96%"/>
  <br/>
  <em>Example rescued false negative: a small L-CC chest-wall mass missed by baseline RetinaNet (score 0.018, rank 5) is promoted to rank 1 (score 0.274, IoU 0.87) by the second-look + cross-view pipeline.</em>
</p>

---

## 4. Probabilistic Cross-View Modeling (CC ↔ MLO)

Radiologists confirm findings across **craniocaudal (CC)** and **mediolateral oblique (MLO)** views using radial distance from the nipple (computed from YOLOv8-L pose MLO landmarks, CC anterior tissue points, and per-image DICOM `ImagerPixelSpacing`).

### Nipple-Distance Geometry & Heavy Tails
- Across 495 one-to-one CC–MLO lesion pairs, the radial nipple-distance difference `r_CC − r_MLO` has median **`+5.2 mm`** and heavy tails (`|gap| p90 = 20.0 mm`, `p99 = 34.9 mm`).
- Under 5-fold held-out log-likelihood, a **heavy-tailed Student-t distribution** (`df = 3.85`, `loc = 5.2 mm`, `scale = 8.7 mm`) significantly outperforms a Gaussian (`+0.139 nats/pair`), avoiding catastrophic false vetoes on compression-shifted true pairs.

<p align="center">
  <img src="assets/figures/crossview_distribution_choice.png" alt="Student-t vs Gaussian distribution fit for CC-MLO nipple-distance gap" width="94%"/>
  <br/>
  <em>Distribution selection for the CC–MLO nipple-distance gap across 495 lesion pairs (5-fold CV held-out log-likelihood and implied log-likelihood ratio).</em>
</p>

### Why Dense / ROI Feature Fusion Failed — and What Worked
- **Failure mechanism of dense FPN fusion, ROI attention fusion, and naive re-scoring (`-3` to `-19 pts`):** Cross-view radial support is a 1D ring prior; injecting it densely into feature maps or naively boosting all partner candidates inflates false alarms near lesions and along the nipple-distance ring, pushing the fixed-FP threshold upward and dropping weak lesions.
- **What worked (Rule B — One-to-One Matching + Appearance Agreement):** Solving **one-to-one Hungarian assignment** between ipsilateral CC and MLO candidates using cross-fitted log-likelihood ratios of `(Student-t nipple-distance gap, box size/aspect ratio, class-profile cosine)` with positive-only lift adds **`+2.5 to +3.5 pts`** cleanly on top of both baseline RetinaNet (`0.707 / 0.790`) and `s2e5 + w0.7 + vflip` (**`0.760 / 0.830`**).
- **Contrastive Cross-View Encoder (`src/detection/contrastive_crossview/`):** A SigLIP CC/MLO crop encoder improves candidate pair AUC by `+0.05–0.08` on all 5 folds, but does not convert to FROC gains because off-centre boxes on missed lesions (`IoU 0.32–0.41`) fall outside GT training jitter.

<p align="center">
  <img src="assets/figures/crossview_mechanism.png" alt="Cross-view radial likelihood ring and dense fusion failure mechanism" width="96%"/>
  <br/>
  <em>Cross-view likelihood ring projecting a CC detection onto the MLO view, candidate re-scoring across the 1 FP/img threshold, and the false-alarm inflation that caused dense feature fusion to fail.</em>
</p>

---

## 5. Repository Structure

```text
VinDrMammo/
├── assets/figures/                        # Curated figures rendered in this README
├── src/
│   ├── detection/                         # Main detection & FN-reduction codebase
│   │   ├── config.py, data.py, model.py   # Multi-detector pipeline (HF DETRs, Torchvision, YOLO)
│   │   ├── engine.py, metrics.py, plots.py# Training loop (EMA, bf16, atomic resume.pt) & FROC/mAP
│   │   ├── backbones.py                   # Mammo-CLIP EfficientNet-B5 weight loader
│   │   ├── zone_analysis.py               # Forbidden-zone sensitivity & GEE statistics
│   │   ├── DETECTORS.md, detection_metrics.md
│   │   ├── prior_knowledge_detection/     # 5-fold CV, compare.py, dissect.py, zone_loss, zone_seg, zone_decision
│   │   ├── second_look/                   # Native-res GMIC-style Mammo-CLIP B5 second-look detector
│   │   ├── four_view_prior/               # Landmark extraction, dense/ROI 4-view fusion, teacher checks
│   │   └── contrastive_crossview/         # SigLIP CC-MLO contrastive encoder, mutual rescue, partner search
│   ├── ForbiddenZones/                    # Early forbidden-zone labeling & multitask experiments
│   ├── classification/                    # Hybrid CNN-ViT & CMMD breast/density classification
│   ├── GMIC_adaptation/                   # GMIC global-local adaptation modules
│   └── sota/                              # Legacy RetinaNet & radiomics baselines
├── utils/                                 # DICOM→PNG conversion & YOLO breast cropping
├── notebooks/                             # Training & annotation notebooks (nnU-Net, MedNeXt, FZ annotator)
└── requirements.txt
```

---

## 6. Setup & Running

### Environment
```bash
git clone <your-repo-url>
cd VinDrMammo
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Key Commands

```bash
# Train 4-class RetinaNet baseline on fold 0 (5-fold study-grouped CV)
PYTHONPATH=. .venv/bin/python -m src.detection.prior_knowledge_detection.main \
  --fold 0 --class_set four_class --model_name torchvision/retinanet_resnet50_fpn_v2 \
  --optimizer sgd --lr 0.005 --epochs 40 --report_checkpoint last

# Train native-resolution Second Look (stage 2 frozen after 5 epochs) on fold 0
PYTHONPATH=. .venv/bin/python -m src.detection.second_look.main \
  --fold 0 --stage2_epochs 5 --resume True

# Paired evaluation against the same-fold baseline (class-agnostic NMS 0.3, McNemar + study bootstrap)
PYTHONPATH=. .venv/bin/python -m src.detection.prior_knowledge_detection.compare \
  --fold 0 \
  --lever_run /path/to/lever_run \
  --baseline_run /path/to/retinanet_baseline_fold0 \
  --agnostic_nms_iou 0.3
```

---

## Active Research Roadmap

Current open engineering priorities (tracked locally in `remedy.txt`):
1. **Cross-family ensembling:** Combine **RT-DETRv2 / D-FINE-L** (strong on Mass, Asymmetry, and Architectural Distortion) with **RetinaNet `s2e5`** on 5-fold OOF.
2. **Proper mammography-pretrained Stage-1 detector:** Fix channel/normalization alignment (`3×` raw grayscale, unfrozen BN, proper backbone LR, small-lesion anchors) for Mammo-CLIP B5 Stage 1 with a mandatory 100-image overfit gate.
3. **Stage-1 variance & benign-mimic mitigation:** Unfreeze early ResNet50 layers, raise negative exposure with training-only BI-RADS-2 upweighting, and test lesion copy-paste + class-agnostic objectness.
4. **Seed variance calibration:** Quantify fold-0 seed SD across multiple random seeds.
