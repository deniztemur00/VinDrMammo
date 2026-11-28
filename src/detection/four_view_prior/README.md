# Four-view probabilistic prior for lesion detection

Goal: reduce **all** detector false negatives at a fixed false-alarm rate (0.5 and 1 FP/image) on VinDr-Mammo by
letting each candidate lesion borrow evidence from the other three views of the same exam, as radiologists do.
Research idea: Deniz Temur (prior-knowledge / coverage-aware detection). Log of decisions and results:
`forbidden_zone_roadmap.txt` (project root).

## 1. Why not a zone (location) prior

Two zone-based levers were tested on RetinaNet v2 and both were null
(`src/detection/prior_knowledge_detection/`):

| Lever | Idea | Result (paired, centre hit, 1 FP/image) |
|---|---|---|
| C | retroareolar boxes weighted x2 in the loss | val -2.5 points, CI spans 0 |
| A | zone-segmentation auxiliary head on FPN P3 | val -5.7, fold 0 +2.2, both CIs span 0 |

A location prior adds little because:

- **It is redundant.** Zone maps are predicted from the same pixels; the detector already encodes location (it raises
  8x fewer false alarms near the nipple and 16x fewer in the medial half).
- **It pushes the wrong way.** The data prior says "few lesions near the nipple", which is the cause of the
  retroareolar weakness, not its cure.
- **It targets few misses.** 34% of misses have no box at all, 58% are small, only 24% lie in forbidden zones.

A prior helps only if it carries information the model does not already have. The other views of the exam do.

## 2. Evidence from the other views

Feasibility on out-of-fold (OOF) baseline predictions, folds 0+1 (650 lesions;
`src/detection/prior_knowledge_detection/cross_view.py`):

- **Same lesion, consistent position.** For lesions boxed in both CC and MLO, the distance to the nipple differs by
  a median of 2.2 mm (robust sigma 9.1 mm; 50% within 7 mm, 90% within 21 mm). The tails are heavier than a Gaussian.
- **Discriminative.** For a lesion missed in one view whose partner was detected in the other, the true box is 7 mm
  from the partner's nipple distance; false candidates in the same image are 21 mm away. Re-weighting by this
  likelihood moves the true box to rank 1 in 27 of 53 images (18 by score alone).
- **Reach.** A one-sided rescue (missed view <- detected partner) reaches 25% of misses. A joint model reaches more:
  82 of the 92 lesions missed in **both** views still have a weak or near-miss box in both views.
- **Asymmetries need the other breast.** 15 of the 30 misses with no box in the other view are asymmetries, which are
  defined by left-right comparison.

## 3. Anatomical coordinate system (landmarks)

Every image gets landmarks in the crop frame (the frame of the detector's predictions and the GT boxes):

| View | Landmark | Source |
|---|---|---|
| MLO | nipple, pectoral line (upper and lower point) | YOLOv8-L pose model `src/models/best_mlo_pectoral_muscle.pt` |
| CC | nipple | anterior-most point of the breast outline (chest wall = image edge) |

`landmarks.py` runs both for all 20,000 images; `validate_landmarks.py` checks the nipple against the nipple derived
from the nnU-Net zone masks (1,766 lesion images). Each candidate gets:

- `r`: distance to the nipple (mm, imager pixel spacing);
- `p`: posterior depth, distance from the chest wall (CC) or the pectoral line (MLO) along the nipple axis. The
  posterior nipple line agrees between CC and MLO within about 1 cm, a standard positioning criterion;
- `h`: signed height above or below the nipple axis (used for left-right alignment).

## 4. Probabilistic model

For candidate `c` in view `v` of breast `b`, with detector logit `s_c` and coordinates `(r_c, p_c, h_c)`:

**Ipsilateral (CC <-> MLO, same breast).** Soft matching to the candidates `j` of the other view `v'`:

```
L_ipsi(c) = pi_single + (1 - pi_single) * sum_j w_j * t(r_c - r_j; mu, sigma, nu) / sum_j w_j,   w_j = sigmoid(s_j)
```

`t` is a Student-t density (heavy tails seen in the data); `mu ~ 2 mm`, `sigma ~ 9 mm` initialise from the
feasibility fit and are learned. `pi_single` covers lesions visible in one view only. Soft weights handle breasts with
several lesions without a hard 1-to-1 assignment, and let two weak candidates support each other.

**Contralateral (left <-> right, same view).** The mirrored position `(r_c, p_c, h_c)` in the other breast is found
through the landmarks. Normal tissue is roughly symmetric; a lesion is what differs. A similarity term
`g_contra(c)` compares the candidate's features with the features at the mirrored position: similar tissue lowers
the lesion probability, a difference raises it.

**Fusion.** The posterior logit adds the evidence terms to the detector logit:

```
logit(c) = s_c + alpha * log(L_ipsi(c) / L_background) + beta * g_contra(c)
```

`alpha`, `beta`, `mu`, `sigma`, `nu`, `pi_single` and the similarity network are learned. With
`alpha = beta = 0` the model is exactly the baseline detector.

## 4b. What was built and tested

**Dense fusion (`fusion.py`, `--fusion_mode dense`) — worse.** The partner view's FPN features were pooled by
nipple-distance band and added back to every pixel at that distance; the other breast's features were sampled at the
mirrored position. On fold 0 it lost 3-4 points of sensitivity against the paired baseline. Diagnosis: the context
spreads spatially (around the lesion and along its whole nipple-distance ring), creating extra boxes that use up the
false-alarm budget.

**ROI-level fusion (`roi_fusion.py`, `--fusion_mode roi`, current).** Fusion happens per candidate box, never per
pixel, so it can re-score boxes but not create new ones:

1. RetinaNet produces its usual candidates (up to 100 per view after NMS; boxes detached).
2. `CandidateEncoder`: RoIAlign 7x7 on FPN P3-P5 -> MLP -> 256-d embedding per candidate.
3. Geometry per candidate (mm, real `ImagerPixelSpacing`, corrected for resizing and augmentation zoom):
   offset from the nipple (dx, dy), nipple distance r, box size, view.
4. `CrossViewAttention`, ipsilateral: each candidate attends to the partner view's candidates. The attention logit is
   appearance (query-key) **plus** the Student-t log-density of the nipple-distance gap (learnable loc, scale, nu;
   initialised at the fitted 5.2 / 8.7 mm, nu 3). A learned **null slot**, gated by the candidate's own geometry, lets
   a lesion with no partner (single-view lesions, MLO-only axillary tail) attend to "nothing" instead of being forced
   into a match. Soft attention handles breasts with several lesions.
5. Same for contralateral (other breast, same view): bias = Student-t on the 2-D distance after nipple alignment.
6. Score head: MLP([embedding, geometry, ipsilateral context, contralateral context]) -> delta;
   `refined logit = detector logit (detached) + delta`. The last layer is zero-initialised, so the model starts as the
   baseline exactly.
7. Loss = RetinaNet focal + GIoU + focal loss on the refined candidate scores (positive IoU >= 0.5 with a GT box,
   ignored 0.4-0.5). One network, trained end to end; gradients reach the backbone through RoIAlign.

Known risk: during training the detector's own candidates on training images become very confident (memorisation),
which can leave the refinement little to learn; compare per-epoch held-out curves against the baseline.

## 5. Training plan

1. **Candidate-level fusion module (first test).** Inputs: top-K candidates per view from the baseline detector
   (score, box, RoI features, landmark coordinates) for all four views of a study. Training data must be honest
   candidates on the training split, which is what the 5-fold OOF baseline predictions provide (a detector scores
   its own training images almost perfectly, 0.91-1.00 sensitivity, so in-sample candidates would be useless).
   Loss: focal loss on candidate labels (centre of the candidate inside a GT box).
2. **End-to-end.** Attach the fusion module to the detector and fine-tune jointly, so the backbone learns features
   that are useful for cross-view matching.

## 6. Evaluation protocol

- Development: 5-fold OOF on the official training split (study-grouped, stratified by lesion presence, seed 3407);
  paired against the baseline on the same folds (~1,380 lesions, detects ~3-point gains).
- Metrics: sensitivity at 0.5 and 1 FP/image (centre-hit rule, class-agnostic; thresholds over all images of the
  fold, normals included), FROC, misses by type (near / weak / no-box) x size x lesion type x zone, McNemar on paired
  lesion hits, study-clustered bootstrap (B = 2000).
- The official 4,000-image test split stays locked until the final evaluation of the chosen method.

## 7. Files

| File | Purpose |
|---|---|
| `landmarks.py` | nipple (CC, MLO) and pectoral line (MLO) for all images, crop frame |
| `validate_landmarks.py` | agreement of the nipple with the zone-mask nipple, in mm |
| `config.py`, `data.py`, `engine.py`, `main.py` | four-view study dataset (landmarks through augmentation), trainer, entry point |
| `fusion.py` | dense FPN fusion (tested, worse) |
| `roi_fusion.py` | ROI-level fusion with Student-t attention bias and null slot (current) |
| `contralateral_check.py` | pixel-level left-right asymmetry check (weak signal) |

Outputs: `/home/deniztemur/Results/FourViewPrior/`.

## 8. Open questions

- CC nipple from the outline can be off when the nipple is not in profile; the validation decides whether CC needs a
  learned landmark model.
- Pairing ground truth: VinDr does not link the same lesion across views; supervision is per-candidate only.
- How much of the gain comes from false-alarm suppression on normal images (unmeasured until landmarks exist for all
  images).
