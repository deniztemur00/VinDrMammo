# Detection metrics: what each number means

A reference for every metric in `metrics.py` and in the result files (`metrics/*_metrics.json`).
All examples use the same small made-up test set, so you can follow one case through every metric.

---

## 0. The running example

Five images. Two contain lesions (3 lesions in total); three are normal.

```
 image A            image B            image C       image D       image E
 1 lesion           2 lesions          normal        normal        normal
 ┌─────────┐       ┌─────────┐       ┌───────┐     ┌───────┐     ┌───────┐
 │  [A1]   │       │ [B1]    │       │       │     │       │     │       │
 │         │       │    [B2] │       │       │     │       │     │       │
 └─────────┘       └─────────┘       └───────┘     └───────┘     └───────┘
```

The detector returns 7 boxes. Each has a **score** (confidence, 0–1):

| Prediction | Image | Score | Lands on | Result |
|---|---|---|---|---|
| p1 | A | 0.95 | lesion A1 | **TP** (true positive) |
| p2 | C | 0.80 | nothing (normal image) | **FP** (false positive) |
| p3 | B | 0.70 | lesion B1 | **TP** |
| p4 | A | 0.60 | A1 again (already found by p1) | **FP**, a duplicate |
| p5 | D | 0.40 | nothing | **FP** |
| p6 | B | 0.30 | lesion B2 | **TP** |
| p7 | E | 0.20 | nothing | **FP** |

---

## 1. IoU: when does a box "hit" a lesion?

**IoU** (intersection over union) measures how much two boxes overlap:

```
        ┌────────────┐                     overlap area
        │  GT box    │          IoU = ─────────────────────
        │     ┌──────┼─────┐            area covered by
        │     │░░░░░░│     │            either box
        └─────┼──────┘     │
              │ predicted  │          0 = no overlap
              └────────────┘          1 = identical boxes
```

| IoU | Picture | Typical use |
|---|---|---|
| ≥ 0.5 | most of the two boxes overlap | **mAP50** and the PR curve (literature standard) |
| ≥ 0.3 | clearly the same spot, sizes may differ | **FROC** in our pipeline (`froc_iou = 0.3`) |
| centre inside box | the predicted box's centre falls inside the GT box | planned **hit rule for the zone analysis** (as in M&M, MICCAI 2023) |

Why 0.3 for FROC: VinDr boxes are radiologist ROIs, not contours. Two boxes on the same mass can differ a lot in size,
especially for vague findings (asymmetry, distortion). 0.5 would count many correct localisations as misses.

### How predictions are matched (`_match_detections`)

Within each image, predictions are processed **from highest to lowest score**:

```
  for each prediction (highest score first):
      find the not-yet-matched GT box with the highest IoU
      if that IoU >= threshold  ->  TP, and that GT box is now "used"
      else                      ->  FP
```

Consequences:
- **Each lesion can be found only once.** A second box on the same lesion is an FP (p4 in the example).
- **Matching is per class.** A mass predicted as "Calcification" is a miss for Mass **and** an FP for Calcification.
  Class-agnostic metrics (below) remove this effect.

---

## 2. FROC: sensitivity at a fixed false-positive budget

**Question it answers:** *"If I accept N false alarms per image, what fraction of lesions does the model find?"*
This is the standard metric in mammography CAD, because a radiologist cares about missed cancers and about false alarms on
every screening image, not about precision.

### Step by step on the example

Pool all predictions from all images, sort by score, and walk down the list. At every step keep two running totals:

- **sensitivity (recall)** = lesions found so far ÷ **all lesions** (here 3)
- **FP per image** = false positives so far ÷ **all images**, normal ones included (here 5)

| Rank | Score | TP/FP | Lesions found | FPs | Sensitivity | FP / image |
|---|---|---|---|---|---|---|
| 1 | 0.95 | TP | 1 | 0 | 0.33 | 0.0 |
| 2 | 0.80 | FP | 1 | 1 | 0.33 | 0.2 |
| 3 | 0.70 | TP | 2 | 1 | 0.67 | 0.2 |
| 4 | 0.60 | FP | 2 | 2 | 0.67 | 0.4 |
| 5 | 0.40 | FP | 2 | 3 | 0.67 | 0.6 |
| 6 | 0.30 | TP | 3 | 3 | 1.00 | 0.6 |
| 7 | 0.20 | FP | 3 | 4 | 1.00 | 0.8 |

Each row is one possible score threshold: "keep every box scoring at least this much".
Plotting sensitivity against FP/image gives the **FROC curve**:

```
 sensitivity
 1.00 ┤                              ●─────────●
      │                              │
 0.67 ┤          ●─────────●─────────●
      │          │
 0.33 ●──────────●
      │
 0.00 ┼────┬────┬────┬────┬────┬────┬────┬────┬
      0   0.1  0.2  0.3  0.4  0.5  0.6  0.7  0.8    FP per image

 read the curve at a vertical line:
   froc@0.1  = 0.33     froc@0.25 = 0.67     froc@0.5 = 0.67     froc@1.0 = 1.00
```

### The FROC numbers in our files

| Key | Meaning | Example |
|---|---|---|
| `froc@0.1/Mass` | best Mass sensitivity while staying at **≤ 0.1** FPs per image | 0.33 |
| `froc@0.25/Mass` | … at ≤ 0.25 FPs per image | 0.67 |
| `froc@0.5/Mass` | … at ≤ 0.5 FPs per image (one false alarm every 2 images) | 0.67 |
| `froc@1.0/Mass` | … at ≤ 1 FP per image | 1.00 |
| `froc@0.5` (no class) | mean of `froc@0.5` over the classes | |
| `froc_mean` | mean over the 4 FP rates **and** the classes, a one-number summary | |

In the deck and in conversation, **F@0.5** and **F@1** mean `froc@0.5` and `froc@1.0`.

**Reading a real number:** D-FINE-L, `froc@1.0/Mass = 0.793` means: *if the threshold is set so the model raises at most
one false Mass alarm per image (over all 4,000 test images), it finds 79.3% of the 237 test masses.*

### Things that are easy to get wrong

- **The denominator of FP/image is all images, including normal ones.** On the official test split that is 4,000 images,
  91% of them normal. That is what makes FROC screening-realistic, and why it changes if you evaluate on lesion images only.
- **A curve can stop early.** We keep at most 100 boxes per image. If the model runs out of boxes before reaching 1 FP
  per image, `froc@1.0` is simply the highest sensitivity it reached.
- **FROC ignores precision.** A model with many low-score boxes is not penalised, as long as the high-score ones are good.

### Operating point: from FP budget to a score threshold

`ClassCurves.score_at_fp_rate(0.5)` returns the **lowest score threshold that still keeps FP/image ≤ 0.5**.
In the example, rows 1–4 have FP/image ≤ 0.5, so the threshold is **0.60**: keep boxes scoring ≥ 0.60.
The zone analysis uses exactly this: each model gets its own threshold so that every model works at the same false-alarm
rate, and then we ask which lesions it found. (D-FINE-L at 0.5 FP/image: score ≥ 0.336.)

---

## 3. Precision–recall curve and mAP50

**Question it answers:** *"When the model raises a box, how often is it right, across all thresholds?"*
This is the standard metric in computer vision papers (COCO, VOC) and in most mammography detection papers.

Same ranked list, but now track **precision** = TP so far ÷ boxes so far (matching at IoU ≥ 0.5):

| Rank | TP/FP | Recall | Precision |
|---|---|---|---|
| 1 | TP | 0.33 | 1/1 = 1.00 |
| 2 | FP | 0.33 | 1/2 = 0.50 |
| 3 | TP | 0.67 | 2/3 = 0.67 |
| 4 | FP | 0.67 | 2/4 = 0.50 |
| 5 | FP | 0.67 | 2/5 = 0.40 |
| 6 | TP | 1.00 | 3/6 = 0.50 |
| 7 | FP | 1.00 | 3/7 = 0.43 |

Precision is then made monotone (at each recall, use the best precision reachable at that recall or higher), and
**AP = area under the PR curve**:

```
 precision
 1.00 ┼████████████
      │████████████
 0.67 ┤████████████████████████
      │████████████████████████
 0.50 ┤████████████████████████████████████
      │████████████████████████████████████
 0.00 ┼───────────┬───────────┬───────────┬
      0         0.33        0.67        1.00   recall

 AP = 0.33×1.00 + 0.33×0.67 + 0.33×0.50 ≈ 0.72   (shaded area)
```

| Key | Meaning |
|---|---|
| `map50/Mass` | AP of the Mass class at IoU ≥ 0.5 (torchmetrics, COCO-style 101-point interpolation) |
| `map50` | mean over the classes ("mean" AP) |

### Why mAP looks so different in different tables

mAP depends heavily on **which images are included**, because every box on a normal image is an FP:

| View | Images | Example (D-FINE-L, Mass) | Used by |
|---|---|---|---|
| All test images | 4,000 (91% normal) | 0.313 | our primary pipeline output |
| Lesion images only | 353 | 0.561 | most papers, e.g. comparable to Mammo-CLIP 0.58 |
| Mammo-CLIP protocol | only images containing that class | (higher still) | Mammo-CLIP's released code |

M&M (MICCAI 2023) reports that dense detectors lose 23–27 AP points once normal images are included; our
0.561 → 0.313 drop is in line with that. **Never compare mAP numbers across papers without checking which images
were evaluated.**

Small print: VOC-style AP (Mammo-CLIP's code) uses all-point interpolation; COCO-style (torchmetrics) samples precision
at 101 recall points. The difference is usually below 0.01.

---

## 4. Image-level AUC

**Question it answers:** *"Ignoring where the box is, can the model tell images with a lesion from images without?"*

For each image and class:
- **image score** = the highest score of any predicted box of that class (0 if none)
- **image label** = 1 if the image has a GT box of that class, else 0

AUC = probability that a random positive image scores higher than a random negative image.

Example (one class): positives A (0.95), B (0.70); negatives C (0.80), D (0.40), E (0.20).

```
   pairs (positive vs negative)      positive higher?
   A 0.95 vs C 0.80                  yes
   A 0.95 vs D 0.40                  yes
   A 0.95 vs E 0.20                  yes
   B 0.70 vs C 0.80                  no     <- the normal image C has a confident FP
   B 0.70 vs D 0.40                  yes
   B 0.70 vs E 0.20                  yes
                                     AUC = 5/6 = 0.83
```

| Key | Meaning |
|---|---|
| `image_auc/Mass` | AUC for "does this image contain a mass?" |

Notes:
- **Location does not matter.** A confident box in the wrong place still raises the image score. Use AUC together with
  FROC, never alone.
- For a class, images that contain only *other* classes count as negatives. A calcification image with a confident
  Mass box lowers `image_auc/Mass`.

---

## 5. Hit score

`hit_score/Mass` = the **median confidence** the model gives to masses it does find (IoU ≥ 0.5): for each GT mass take
the highest score among overlapping predictions, then the median over found masses.

Example: A1 found at 0.95, B1 at 0.70, B2 at 0.30 → hit score = **0.70**.

It is a calibration check, not an accuracy metric. A low hit score with good FROC means the model finds lesions but with
low confidence. Low hit scores were one symptom of the old ground-truth leak in the RT-DETR denoising mask.

---

## 6. Class-agnostic ("any lesion") metrics

Not in `metrics.py` itself; computed in `.scratch/dfine_2026-10-25/positive_only_metrics.py`:
- every predicted label is replaced by one class, "lesion";
- GT boxes that carry two labels (e.g. mass + calcification on the same box) are merged into one;
- then FROC, mAP50 and image AUC are computed as above.

**Question it answers:** *"Did the model put a box on the lesion, whatever it called it?"*
This is the main metric for the forbidden-zone study, because a radiologist looks at the marked spot whatever the label.
In the example, a mass predicted as "Calcification" is a miss per class but a **hit** class-agnostically.

In the deck this is the **"Any lesion F@1"** column. It is only comparable between models that use the same 4 classes
(Mammo-CLIP's released detector covers mass and calcification only).

---

## 7. Cheat sheet

| Metric | Matching | Images in the denominator | Higher is better | Use it to say… |
|---|---|---|---|---|
| `froc@r/Class` | IoU ≥ 0.3, per class | FP/image over **all** images | yes | "finds X% of lesions at r false alarms per image" |
| `froc_mean` | IoU ≥ 0.3 | all images | yes | one-number FROC summary |
| `map50/Class` | IoU ≥ 0.5, per class | all images (pipeline) or lesion images (literature) | yes | "comparable to paper Y" (same image set only!) |
| `image_auc/Class` | none (location ignored) | all images | yes | "separates lesion vs normal images" |
| `hit_score/Class` | IoU ≥ 0.5 | lesions found | (calibration) | "confidence on found lesions" |
| any-lesion FROC | IoU ≥ 0.3, labels ignored | all images | yes | zone analysis and model ranking for this study |

### Where each number lives

| File | Contents |
|---|---|
| `<run>/metrics/test_metrics.json` | all keys above, per class, on all 4,000 test images |
| `<run>/metrics/test_predictions.csv` | every kept box (≤ 100 per image) in crop coordinates, for re-analysis |
| `<run>/plots/test/froc.png`, `precision_recall.png`, `image_roc.png` | the curves from §2–§4 |
| `.scratch/benchmark_2026-10-25/test_summary_5models.txt` | lesion-only mAP50 and any-lesion metrics |
