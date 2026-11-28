# Second look: GMIC-style high-resolution ROI re-scoring

Part of the FN-reduction study (see `forbidden_zone_roadmap_v2.txt`, sections 7-8). 88% of the baseline's remaining
misses at 1 FP/image already have a box on the lesion, so the problem is mostly ranking. Half of them are small
lesions, which the 2048x1024 canvas (≈0.113 mm/px) under-resolves. This model takes a second look at every stage-1
proposal in a crop cut from the native-resolution image (≈0.085 mm/px) and re-scores it.

## Model (one network, one loop, one checkpoint)

```
breast-crop PNG (native) ── mirror R ──┬── fit to 2048x1024 canvas ── augment ── RetinaNet v2 (stage 1) ── proposals
                                        │                                                                       │
                                        └── same flip/affine/gamma replayed on native ── RoIAlign crops (GPU) ◄──┘
                                                                                             │
                                                                     Mammo-CLIP B5 encoder + linear (stage 2)
                                                                                             │
                              fused logit = 0.5 · logit(stage-1 score) + 0.5 · stage-2 logit
```

- **Stage 1**: COCO-pretrained torchvision RetinaNet v2, identical to the baseline: same data, 1:1 normal sampling,
  augmentations, SGD 0.005, warmup + cosine, 40 epochs, EMA 0.9995, last EMA reported.
- **Proposals**: the stage-1 output (score 0.001, per-class NMS 0.5, top 100) followed by class-agnostic NMS 0.3,
  ≈23 boxes per image. They come from the current model on the current training image (in place, no offline cache).
- **Crops**: square, centred on the box, side = max(2 × longest box side, 10 mm), cut with `roi_align` from the
  native-resolution GPU tensor to 384x384. Area averaging is used when the crop is downsampled. Only lesions under
  ≈22 mm get finer pixels than the canvas; for larger ones stage 2 is a second, mammography-pretrained context classifier.
- **Stage 2**: Mammo-CLIP EfficientNet-B5 (timm `tf_efficientnet_b5_ns`, image encoder including `conv_head`),
  global average pooling, dropout 0.2, linear to one class-agnostic logit. Gradient checkpointing is on (memory).
  AdamW 1e-4, weight decay 1e-4, same schedule as stage 1. Stage 2 never sees the stage-1 score.
- **Fusion**: a fixed average of the two logits, with no learned weights and no calibration. A constant offset of
  either logit does not change the ranking.

## The trap and how sampling avoids it

Inside one model, stage 1's proposals on its own training images are memorised: lesions score ~1 and confident false
alarms are rare, while at test time lesions are faint and false alarms are confident. The previous ROI refiner trained on
exactly these candidates and lost 6-13 points. Here stage 2 is trained Faster R-CNN style on 8 ROIs per image:

| image    | positives                                                      | hard negatives                 | easy negatives               |
|----------|----------------------------------------------------------------|--------------------------------|------------------------------|
| positive | per GT: 2 jittered copies (±20% shift, ×[0.8, 1.25] size) + best proposal with IoU ≥ 0.5; cap 4 | 2 of the top-16 proposals with IoU < 0.3 | fill to 8: random tissue boxes |
| normal   | –                                                              | 4                              | 4                            |

Labels come from IoU with GT only (≥ 0.5 positive, < 0.3 negative, in between ignored). Easy-negative sizes are drawn
from the training GT size distribution in mm. The labelled ROIs are ≈21% positive. The loss is the RetinaNet loss
plus 1.0 × the mean BCE of the stage-2 logits.

## Augmentation consistency

The canvas pipeline is unchanged from the baseline (albumentations `ReplayCompose`). The replayed Affine matrix is in
canvas pixels, so it is conjugated into native pixels (`N = S⁻¹ M S` in pixel-centre coordinates) before warping the
native image. Flip, gamma and brightness/contrast use the same parameters; Gaussian noise is applied to the canvas only.

## Files

| file          | content                                                                    |
|---------------|----------------------------------------------------------------------------|
| `config.py`   | `SecondLookConfig` (baseline values + crop/sampling/stage-2 settings)       |
| `data.py`     | dual-frame dataset (canvas + augmented native image), Affine conjugation   |
| `crops.py`    | crop geometry and GPU RoIAlign                                             |
| `sampling.py` | `RoiSampler` (jittered GT, proposal positives, hard and easy negatives)    |
| `model.py`    | `ROIClassifier`, `SecondLookDetector` (train forward, single-image predict) |
| `engine.py`   | `SecondLookTrainer` (two optimisers, one EMA, fused + stage-1 diagnostics) |
| `main.py`     | training entry point                                                       |
| `sanity.py`   | alignment, sampling, gradient isolation, smoke timing checks               |

## Run

```
PYTHONPATH=. .venv/bin/python -m src.detection.second_look.sanity {alignment,sampling,gradients,smoke}
PYTHONPATH=. .venv/bin/python -m src.detection.second_look.main --fold 0
PYTHONPATH=. .venv/bin/python -m src.detection.prior_knowledge_detection.compare --fold 0 \
  --lever_run /home/deniztemur/Results/PriorKnowledge/second_look_b5_e40_fold0 \
  --baseline_run /home/deniztemur/Results/PriorKnowledge/retinanet_r50_fpn_v2_four_class_e40_baseline_fold0 \
  --agnostic_nms_iou 0.3
```

Inference needs only one image and its DICOM pixel spacing (for the 10 mm minimum crop).
