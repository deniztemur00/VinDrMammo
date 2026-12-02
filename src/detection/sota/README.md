# SOTA Mammography Detection Pipeline (`src/detection/sota`)

Two-stage single-image (**Track 1**) mammography detection architecture pairing a global transformer proposal detector (**RT-DETRv2-R50vd**) with a native-resolution **Dual-Context Multi-Task UPMC Mammo-CLIP B5** Stage-2 refiner.

## Architecture

```text
Breast-cropped native PNG (8-bit, R mirrored to chest-wall-left)
  │
  ├──► Stage 1: RT-DETRv2-R50vd (2048×1024, 3-ch [raw, CLAHE, blur], 24 ep)
  │      └─► Top-30 agnostic-NMS-0.3 boxes + continuous 4-class logits z_s1[0..3]
  │
  └──► Stage 2: Shared UPMC Mammo-CLIP B5 (116 FrozenBatchNorm2d, drop_path=0.2)
         ├─ Tight crop (1.5× box, min 10 mm → 384×384 native grayscale_3x)
         ├─ Wide crop  (3.5× box, min 40 mm → 384×384 native grayscale_3x)
         └─ LayerNorm(4096) → Linear(512) → GELU → Dropout(0.3)
              ├─ Head A: z_obj (binary lesionness; jittered GT + BI-RADS-2 hard negatives)
              └─ Head B: z_cls[0..3] (multi-label 4-class sigmoid; resolves multi-label GT collisions)

Inference Fusion (Single-View Track 1, NO TTA):
  • Class-agnostic FROC: sigmoid(w · max_c z_s1[c] + (1 - w) · z_obj)
  • 4-class mAP50:       sigmoid(w · z_s1[c] + (1 - w) · (z_obj + 0.5 · z_cls[c]))
```

## Verified Fold-0 Benchmarks (3,204 Val Images, 325 Unique / 356 Exploded GT Boxes)

Official 4,000-image test split stays **LOCKED** until 5-fold confirmation completes.

| Model (Single Model, NO TTA) | Track 1 `@0.5 / @1.0` | Track 2 (`+ Rule B`) `@0.5 / @1.0` | All-Img 4-cls mAP50 | Lesion-Only 4-cls mAP50 | Agnostic AP50 (ALL / LES) |
|---|---:|---:|---:|---:|---:|
| Baseline `RetinaNet-R50` | 0.665 / 0.723 | 0.692 / 0.760 | 0.177 | 0.250 | — |
| Stage 1 `RT-DETRv2-R50` (24 ep) | 0.668 / 0.775 | 0.659 / 0.766 | 0.175 *(0.162 top-30)* | 0.259 | 0.259 / 0.468 |
| `RT-DETRv2-R50 + s2e5` (1-scale binary S2) | 0.689 / 0.800 | 0.720 / 0.819 | 0.180 | 0.263 | 0.282 / 0.475 |
| **SOTA (`w=0.5 logit`, ep 8 EMA)** | **0.714 / 0.803** *(FROC mean 0.697, `@2.0` 0.883)* | **0.717 / 0.822** *(p=0.017 vs `s2e5 x2`)* | **0.2033** *(M .435 C .327 A .034 D .017)* | **0.3116** *(M .648 C .444 A .109 D .046)* | **0.294 / 0.480** |
| **SOTA (`w=0.7 logit`, ep 8 EMA)** | **0.723 / 0.800** | 0.714 / 0.809 | **0.2011** *(M .438 C .329 A .029 D .009)* | **0.3207** *(M .659 C .460 A .120 D .044)* | **0.295 / 0.490** |

## Files

| File | Purpose |
|---|---|
| `config.py` | `SotaConfig` dataclass with verified champion defaults |
| `proposals.py` | Stage-1 RT-DETRv2 proposal + continuous 4-class logit extractor |
| `data.py` | Canonical mirroring, anti-memorization multi-label ROI sampler, synchronized dual-crop augs |
| `model.py` | `DualContextStage2` (UPMC B5 + FrozenBN guard + Heads A/B), optimizer audit, logit/blend fusion |
| `evaluate.py` | FROC (`@0.5/@1.0`), 4-class & agnostic mAP50 (all-img & lesion-only), BI-RADS FA audit, CSV export |
| `engine.py` | `DualContextTrainer` with mandatory overfit gate, atomic `resume.pt`, EMA, schema-safe CSV logs |
| `inference.py` | `SingleImageSotaPipeline` end-to-end single-image predictor |
| `main.py` | CLI entry point (`extract`, `overfit`, `train`, `eval`) |
| `sanity.py` | Fast unit & pre-flight verification suite |

## Usage

```bash
# 1. Run unit / pre-flight sanity suite
PYTHONPATH=. .venv/bin/python -m src.detection.sota.sanity

# 2. Extract Stage-1 RT-DETRv2 proposals + 4-class logits for a fold
PYTHONPATH=. .venv/bin/python -m src.detection.sota.main --mode extract --fold 0 \
  --stage1_checkpoint /home/deniztemur/Results/PriorKnowledge/rtdetrv2_r50_four_class_e24_fold0/models/last

# 3. Mandatory 100-image overfit gate
PYTHONPATH=. .venv/bin/python -m src.detection.sota.main --mode overfit --fold 0

# 4. Train Dual-Context Stage 2 (8 ep, eval every 2, atomic resume)
PYTHONPATH=. .venv/bin/python -m src.detection.sota.main --mode train --fold 0 --resume

# 5. Evaluate a saved Stage-2 checkpoint on held-out fold
PYTHONPATH=. .venv/bin/python -m src.detection.sota.main --mode eval --fold 0 \
  --checkpoint_dir /home/deniztemur/Results/PriorKnowledge/dual_context_stage2_rtdetrv2_e8_fold0/models/last
```
