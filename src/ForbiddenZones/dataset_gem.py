"""Per-breast VinDr-Mammo dataset — BI-RADS only (bottom-up debugging phase).

Radiologist guidance (2026-07-17): a single 4-view/study diagnosis is clinically
wrong — the two breasts differ and must be assessed separately. So the unit here
is a BREAST (study_id + laterality), fused from its CC + MLO views, labelled with
that breast's own `breast_birads`. This removes the study-max label noise: no
healthy contralateral view carries a severe label anymore.

Label choice: `breast_birads` (present on 100% of rows, all 5 classes, per-breast)
NOT `finding_birads` (90% null, only 3/4/5, per-lesion). See claude_logs.txt.

Pass `birads_map` built over the FULL dataframe to both splits so a split missing
a rare class can't shift indices (the map-disagreement gotcha, claude_logs.txt).
"""

import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2


class MammoDataset(Dataset):
    def __init__(self, df, split="train", img_size=384, birads_map=None,
                 no_aug=False, nlm_h=0):
        self.df = df
        self.img_size = (img_size, img_size)
        # Non-local-means denoising strength, applied to the raw grayscale image
        # on BOTH splits (deterministic preprocessing, not augmentation — keeps
        # train/val distributions matched). 0 disables it. Small h (~3-7) removes
        # sensor grain while preserving microcalcification edges; too large erases
        # the fine detail BI-RADS 4/5 depends on.
        self.nlm_h = nlm_h
        # Diagnostic escape hatch: force the clean resize+normalize pipeline even
        # on the train split, so debugging isn't confounded by augmentation
        # (Karpathy: turn off all bells and whistles while diagnosing).
        self.no_aug = no_aug
        # MUST be the cropped dir: raw scans are ~87% black canvas and the
        # black-dominated tensors collapse training (diagnosed 2026-07-17,
        # see claude_logs.txt).
        self.dataset_path = "/home/deniztemur/Dataset/vindrmammo_findings_dataset_cropped/"
        self.split = split

        # One sample == one breast. A breast may miss a view; zeros fill it.
        self.grouped_df = self.df.groupby(["study_id", "laterality"])
        self.breast_ids = list(self.grouped_df.groups.keys())

        self.view_order = ["CC", "MLO"]

        # Inject a map built over the full df; falling back to a per-split map
        # is only safe when every class is present in this split.
        self.birads_map = birads_map or {
            label: idx for idx, label in enumerate(sorted(df["breast_birads"].unique()))
        }
        self.num_classes = len(self.birads_map)

        print(f"Split: {split} | breasts: {len(self.breast_ids)} | "
              f"BI-RADS map: {self.birads_map}")

        self.augment = (
            self._get_train_augmentation()
            if split == "train" and not no_aug
            else self._get_test_augmentation()
        )

    def _get_test_augmentation(self):
        target_h, target_w = self.img_size
        return A.Compose(
            [
                # Direct stretch instead of LongestMaxSize+Pad: the YOLO-cropped
                # images are tall/narrow, letterboxing wastes 75-90% of the tensor
                # on black padding (see claude_logs.txt).
                A.Resize(target_h, target_w),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

    def _get_train_augmentation(self):
        target_h, target_w = self.img_size
        return A.Compose(
            [
                A.Resize(target_h, target_w),
                A.CLAHE(clip_limit=1.5, tile_grid_size=(8, 8), p=0.7),
                A.ShiftScaleRotate(
                    shift_limit=0.0625,
                    scale_limit=0.1,
                    rotate_limit=15,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5,
                ),
                A.RandomGamma(gamma_limit=(80, 110), p=0.3),
                # GaussNoise removed 2026-07-21: it ADDED colored speckle that
                # corrupted ~1/3 of samples (net_doctor grid). Denoising the
                # signal (NLM, see __getitem__) is the right direction, not
                # injecting noise into a modality where noise IS the enemy.
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

    def __len__(self):
        return len(self.breast_ids)

    def _breast_birads_label(self, breast_views_df) -> int:
        """This breast's BI-RADS. All rows of a breast share one `breast_birads`;
        max is a defensive no-op against the rare duplicate-annotation row."""
        max_idx = -1
        for _, row in breast_views_df.iterrows():
            idx = self.birads_map.get(row["breast_birads"], -1)
            if idx > max_idx:
                max_idx = idx
        return max_idx if max_idx >= 0 else 0

    def compute_label_distribution(self) -> np.ndarray:
        """Per-breast BI-RADS counts — metadata only, no image decoding."""
        counts = np.zeros(self.num_classes, dtype=np.int64)
        for breast_id in self.breast_ids:
            counts[self._breast_birads_label(self.grouped_df.get_group(breast_id))] += 1
        return counts

    def __getitem__(self, idx):
        breast_id = self.breast_ids[idx]
        breast_views_df = self.grouped_df.get_group(breast_id)
        _, laterality = breast_id

        label = torch.tensor(self._breast_birads_label(breast_views_df), dtype=torch.long)

        images_by_view = {}
        for _, row in breast_views_df.iterrows():
            img_path = os.path.join(
                self.dataset_path, row["study_id"], row["image_id"] + ".png"
            )
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue

            # NLM denoise on the single-channel image (before RGB duplication),
            # where it's cheapest and edge-preserving. Deterministic on both splits.
            if self.nlm_h > 0:
                img = cv2.fastNlMeansDenoising(img, None, h=self.nlm_h,
                                               templateWindowSize=7,
                                               searchWindowSize=21)

            # Flip right breasts so every breast faces the same way (chest wall
            # on the left) — lets the shared backbone see a consistent geometry.
            if laterality == "R":
                img = cv2.flip(img, 1)

            image = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            augmented = self.augment(image=image)
            images_by_view[row["view_position"]] = augmented["image"]

        view_tensors = []
        C, H, W = 3, self.img_size[0], self.img_size[1]
        for view in self.view_order:
            view_tensors.append(
                images_by_view.get(view, torch.zeros((C, H, W), dtype=torch.float32))
            )

        return torch.stack(view_tensors, dim=0), label
