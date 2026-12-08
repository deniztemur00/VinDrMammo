# SOTA Mammography Detection Pipeline (`src/detection/sota`)

Two-stage single-image (**Track 1**) mammography detection architecture pairing a global transformer proposal detector (**RT-DETRv2-R50vd**) with a native-resolution **Dual-Context Multi-Task UPMC Mammo-CLIP B5** Stage-2 refiner, plus **5-fold WBF ensembling + pre-pad vertical-flip TTA** inference.

## Architecture

```text
Breast-cropped native PNG (8-bit, R mirrored to chest-wall-left)
  │
  ├──► Stage 1: RT-DETRv2-R50vd (2048×1024, 3-ch [raw, CLAHE, blur], 24 ep)
  │      └─► Top-30 agnostic-NMS-0.3 boxes + continuous 4-class logits z_s1[0..3]
  │          (5-fold × 2 pre-pad vflip TTA -> WBF IoU 0.55 -> Top-25)
  │
  └──► Stage 2: Shared UPMC Mammo-CLIP B5 (116 FrozenBatchNorm2d, drop_path=0.2)
         ├─ Tight crop (1.5× box, min 10 mm → 384×384 native grayscale_3x)
         ├─ Wide crop  (3.5× box, min 40 mm → 384×384 native grayscale_3x)
         └─ LayerNorm(4096) → Linear(512) → GELU → Dropout(0.3)
              ├─ Head A: z_obj (binary lesionness; jittered GT + BI-RADS-2 hard negatives)
              └─ Head B: z_cls[0..3] (multi-label 4-class sigmoid; resolves multi-label GT collisions)
              (averaged across 5 folds × 2 vflip TTA passes)

Inference Fusion:
  • Class-agnostic FROC: sigmoid(w · logit(s1_score) + (1 - w) · z_obj)
  • 4-class mAP50:       sigmoid(w · z_s1[c] + (1 - w) · (z_obj + 0.5 · z_cls[c]))
```

## Verified Benchmarks (5-Fold CV & One-Shot Official 4,000-Image Test)

| Split / Configuration | Track 1 `@0.5 / @1.0` | Track 2 (`+ Rule B`) `@0.5 / @1.0` | 4-View Anat `@0.5 / @1.0` | ALL 4-cls mAP50 | LES 4-cls mAP50 (`w=0.5`/`0.7`) | Agnostic AP50 (ALL / LES) |
|---|---:|---:|---:|---:|---:|---:|
| **5-Fold OOF CV** (`16,000` imgs, single model, NO TTA) | 0.7440 / 0.8315 | 0.7649 / 0.8500 | 0.7732 / 0.8494 | 0.1998 | 0.3021 / — | 0.3149 / 0.5125 |
| **Official Test** (`4,000` imgs, Single-Fold mean, NO TTA) | 0.8085 / 0.8738 | 0.8232 / 0.8846 | — | 0.2376 | 0.3275 / 0.3425 | 0.3524 / 0.5330 |
| **Official Test — 5-Fold Ensemble (NO TTA, 5 passes)** | 0.8109 / 0.8889 | 0.8251 / 0.9031 | 0.8274 / 0.8983 | **0.2702** | **0.3701 / 0.3837** | **0.3681 / 0.5678** |
| **Official Test — 5-Fold + `×2` VFlip TTA (10 passes)** | **0.8132 / 0.9031** | **0.8369 / 0.9054** | **0.8463 / 0.9078** | 0.2625 | 0.3637 / 0.3671 | 0.3672 / 0.5605 |

## Files

| File | Purpose |
|---|---|
| `config.py` | `SotaConfig` dataclass with verified champion defaults |
| `proposals.py` | Stage-1 RT-DETRv2 proposal + continuous 4-class logit extractor |
| `data.py` | Canonical mirroring, anti-memorization multi-label ROI sampler, synchronized dual-crop augs |
| `model.py` | `DualContextStage2` (UPMC B5 + FrozenBN guard + Heads A/B), optimizer audit, logit/blend fusion |
| `evaluate.py` | FROC (`@0.5/@1.0`), 4-class & agnostic mAP50 (all-img & lesion-only), BI-RADS FA audit, CSV export |
| `engine.py` | `DualContextTrainer` with mandatory overfit gate, atomic `resume.pt`, EMA, schema-safe CSV logs |
| `inference.py` | `EnsembleSotaPipeline` (5-fold WBF + pre-pad vflip TTA + batched dataset mode), `SingleImageSotaPipeline`, CLI |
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

# 6. Run 5-fold ensemble + x2 vertical-flip TTA inference on a single image
PYTHONPATH=. .venv/bin/python -m src.detection.sota.inference \
  --image /path/to/breast_crop.png --laterality L --five_fold --vflip_tta
```

### Python API (5-Fold Ensemble + `×2` VFlip TTA)

```python
from src.detection.sota import EnsembleSotaPipeline

pipe = EnsembleSotaPipeline.from_five_fold(vflip_tta=True)  # 5x S1 WBF + 5x S2, x2 vflip TTA
out = pipe.predict("/path/to/breast_crop.png", laterality="L", mm_per_px=0.085)
# out["agnostic"]   -> {"boxes", "scores", "labels"}
# out["four_class"] -> {"boxes", "scores", "labels"}
```
