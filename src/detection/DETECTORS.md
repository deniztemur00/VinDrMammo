# Detector models: reading list

One line per model and a link to the paper. Every arXiv ID was checked against the arXiv API (2026-10-26).
alphaXiv links open the same paper with discussion and annotations.
Results for our runs are in `detection_benchmark_2026-10-26.pptx` (project root) and `forbidden_zone_roadmap.txt`.

---

## 1. Benchmarked detectors

| Model | One-line summary | Paper | Weights we used |
|---|---|---|---|
| **Faster R-CNN** | Two-stage detector: a region proposal network suggests boxes, a second head classifies and refines them. | [arXiv 1506.01497](https://arxiv.org/abs/1506.01497) · [alphaXiv](https://www.alphaxiv.org/abs/1506.01497) | torchvision `fasterrcnn_resnet50_fpn_v2`, COCO |
| ↳ v2 recipe | The torchvision "v2" weights follow this improved training recipe (longer schedule, large-scale jitter). | [arXiv 2111.11429](https://arxiv.org/abs/2111.11429) · [alphaXiv](https://www.alphaxiv.org/abs/2111.11429) | |
| **RetinaNet** | One-stage dense detector; introduced focal loss so the rare foreground anchors are not drowned by easy background. | [arXiv 1708.02002](https://arxiv.org/abs/1708.02002) · [alphaXiv](https://www.alphaxiv.org/abs/1708.02002) | torchvision `retinanet_resnet50_fpn_v2`, COCO |
| **YOLO11-L** | Ultralytics' 2024 one-stage real-time detector (C3k2 blocks, spatial attention). No official paper; this is an independent overview. | [arXiv 2410.17725](https://arxiv.org/abs/2410.17725) · [alphaXiv](https://www.alphaxiv.org/abs/2410.17725) | Ultralytics `yolo11l.pt`, COCO |
| **RT-DETR** | First real-time end-to-end DETR: hybrid CNN encoder plus a transformer decoder with one-to-one matching, so no NMS. | [arXiv 2304.08069](https://arxiv.org/abs/2304.08069) · [alphaXiv](https://www.alphaxiv.org/abs/2304.08069) | |
| **RT-DETRv2** | RT-DETR plus "bag of freebies": per-level sampling points, discrete sampling, better training strategy. | [arXiv 2407.17140](https://arxiv.org/abs/2407.17140) · [alphaXiv](https://www.alphaxiv.org/abs/2407.17140) | HF `PekingU/rtdetr_v2_r50vd`, COCO |
| **D-FINE** | RT-DETR-style detector that predicts box edges as probability distributions refined layer by layer (FDR) with self-distillation (GO-LSD). | [arXiv 2410.13842](https://arxiv.org/abs/2410.13842) · [alphaXiv](https://www.alphaxiv.org/abs/2410.13842) | HF `ustc-community/dfine-large-coco` |
| **YOLO-World** | Open-vocabulary YOLO: class names are text embeddings (CLIP) fused into the detector, so classes are set by prompt. | [arXiv 2401.17270](https://arxiv.org/abs/2401.17270) · [alphaXiv](https://www.alphaxiv.org/abs/2401.17270) | (base of MedROV) |
| **MedROV** | YOLO-World-L retrained on Omnis-600K (24 public medical datasets, 9 modalities, no mammography) with a BiomedCLIP text encoder. Preprint. | [arXiv 2511.20650](https://arxiv.org/abs/2511.20650) · [alphaXiv](https://www.alphaxiv.org/abs/2511.20650) | HF `toobatehreemsheikh/MedROV` |
| **Mammo-CLIP** (RetinaNet) | Mammography CLIP (EfficientNet-B5 image encoder trained on mammograms + reports); the released detector is a RetinaNet on that encoder. MICCAI 2024. | [arXiv 2405.12255](https://arxiv.org/abs/2405.12255) · [alphaXiv](https://www.alphaxiv.org/abs/2405.12255) | HF `shawn24/Mammo-CLIP`, `Mammo-CLIP-Detection.zip` (evaluated as released) |

## 2. Tested and not included

| Model | One-line summary | Paper | Why not included |
|---|---|---|---|
| **Deformable DETR** | DETR with sparse deformable attention over multi-scale features; fixes DETR's slow convergence. | [arXiv 2010.04159](https://arxiv.org/abs/2010.04159) · [alphaXiv](https://www.alphaxiv.org/abs/2010.04159) | ~13 h for 40 epochs at 2048×1024 (batch 1), slow to fit |
| **Grounding DINO** | Open-set detector: DINO detector fused with a BERT text encoder, trained on grounding data. | [arXiv 2303.05499](https://arxiv.org/abs/2303.05499) · [alphaXiv](https://www.alphaxiv.org/abs/2303.05499) | (base of MM-Grounding-DINO) |
| **MM-Grounding-DINO** | OpenMMLab's open re-implementation of Grounding DINO with a larger, fully public training set. | [arXiv 2401.02361](https://arxiv.org/abs/2401.02361) · [alphaXiv](https://www.alphaxiv.org/abs/2401.02361) | ~19 h for 40 epochs; could not fit 100 images in the overfit test |
| **RF-DETR** | Real-time DETR with a DINOv2 backbone, tuned by neural architecture search; strong transfer to new domains. ICLR 2026. | [arXiv 2511.09554](https://arxiv.org/abs/2511.09554) · [alphaXiv](https://www.alphaxiv.org/abs/2511.09554) | Classification did not learn at 2048×1024 (2 attempts); needs a dedicated debug |
| **Exemplar Med-DETR** | Grounded DETR with class-specific exemplar features and iterative hard-negative training; best published VinDr-Mammo mAP50 (0.70 / 0.55). MICCAI 2025. | [arXiv 2507.19621](https://arxiv.org/abs/2507.19621) · [alphaXiv](https://www.alphaxiv.org/abs/2507.19621) | No code or weights; arXiv version withdrawn |
| **nnDetection** | Self-configuring medical detection framework (Retina U-Net), the detection counterpart of nnU-Net. MICCAI 2021. | [arXiv 2106.00817](https://arxiv.org/abs/2106.00817) · [alphaXiv](https://www.alphaxiv.org/abs/2106.00817) | Built for 3D volumes |

## 3. Background: architectures the models build on

| Paper | Why it matters here | Link |
|---|---|---|
| **DETR** | The original set-prediction detector (Hungarian matching, no NMS); RT-DETR, D-FINE, RF-DETR and Grounding DINO descend from it. | [arXiv 2005.12872](https://arxiv.org/abs/2005.12872) · [alphaXiv](https://www.alphaxiv.org/abs/2005.12872) |
| **DINO (DETR)** | Contrastive denoising + mixed query selection; the decoder design behind Grounding DINO and Foundation X. | [arXiv 2203.03605](https://arxiv.org/abs/2203.03605) · [alphaXiv](https://www.alphaxiv.org/abs/2203.03605) |
| **DEIM / DEIMv2** | Faster-converging matching for real-time DETRs; DEIMv2 adds DINOv3 features. Not run (not in `transformers`). | [arXiv 2412.04234](https://arxiv.org/abs/2412.04234) · [arXiv 2509.20787](https://arxiv.org/abs/2509.20787) |
| **YOLOv12** | Attention-centric YOLO; the model used in the J. Imaging 2025 mammography benchmark. | [arXiv 2502.12524](https://arxiv.org/abs/2502.12524) · [alphaXiv](https://www.alphaxiv.org/abs/2502.12524) |
| **EfficientNet** | Compound-scaled CNN; Mammo-CLIP's image encoder is EfficientNet-B5. | [arXiv 1905.11946](https://arxiv.org/abs/1905.11946) · [alphaXiv](https://www.alphaxiv.org/abs/1905.11946) |
| **DINOv2** | Self-supervised ViT features; RF-DETR's backbone. | [arXiv 2304.07193](https://arxiv.org/abs/2304.07193) · [alphaXiv](https://www.alphaxiv.org/abs/2304.07193) |
| **CLIP** | Image-text contrastive model; YOLO-World's default text encoder (ViT-B/32). | [arXiv 2103.00020](https://arxiv.org/abs/2103.00020) · [alphaXiv](https://www.alphaxiv.org/abs/2103.00020) |
| **BiomedCLIP** | CLIP trained on 15M PubMed figure-caption pairs; MedROV's text encoder (we rebuilt its text tower with `transformers`). | [arXiv 2303.00915](https://arxiv.org/abs/2303.00915) · [alphaXiv](https://www.alphaxiv.org/abs/2303.00915) |

## 4. Mammography papers we compare against

| Paper | What to take from it | Link |
|---|---|---|
| **VinDr-Mammo** (Sci Data 2023) | The dataset: 5,000 exams, BI-RADS, density and lesion boxes; official train/test split. | [arXiv 2203.11205](https://arxiv.org/abs/2203.11205) · [alphaXiv](https://www.alphaxiv.org/abs/2203.11205) |
| **M&M** (MICCAI 2023) | Why normal images must be in training and testing (dense detectors lose 23–27 AP); recall at fixed FP/image; centre-in-box hit rule. | [arXiv 2308.06420](https://arxiv.org/abs/2308.06420) · [alphaXiv](https://www.alphaxiv.org/abs/2308.06420) |
| **Mammo-CLIP** (MICCAI 2024) | Released VinDr detector; trains and tests on lesion images only, at 512×512. | [arXiv 2405.12255](https://arxiv.org/abs/2405.12255) · [alphaXiv](https://www.alphaxiv.org/abs/2405.12255) |
| **Exemplar Med-DETR** (MICCAI 2025) | Current best VinDr numbers and the baseline table we quote (YOLOv3, Faster R-CNN, RetinaNet, Grounding DINO). | [arXiv 2507.19621](https://arxiv.org/abs/2507.19621) · [alphaXiv](https://www.alphaxiv.org/abs/2507.19621) |
| **Abdikenov et al.** (J. Imaging 2025) | Multi-detector benchmark on INbreast / CBIS-DDSM / VinDr at 640 px (calcification mAP50 0.014). | [doi 10.3390/jimaging11090314](https://doi.org/10.3390/jimaging11090314) · [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12470960/) |
| **Mammo-FM** (2025) | Larger mammography foundation model from the Mammo-CLIP group (encoder only; not used). | [arXiv 2512.00198](https://arxiv.org/abs/2512.00198) · [alphaXiv](https://www.alphaxiv.org/abs/2512.00198) |

## 5. Suggested reading order

1. Faster R-CNN → RetinaNet: the two classic families every mammography paper compares against.
2. DETR → RT-DETR → RT-DETRv2 → D-FINE: the line our two strongest models come from.
3. M&M: the evaluation argument behind our protocol (normal images, FP/image, centre hit rule).
4. Mammo-CLIP and Exemplar Med-DETR: the published VinDr numbers in our comparison table.
5. YOLO-World → MedROV (+ BiomedCLIP): the medical-pretraining arm.
