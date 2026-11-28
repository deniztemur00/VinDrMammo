from torch.utils.data import Dataset
import torch
import os

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2  # Import cv2 for border_mode constant


class MammoDataset(Dataset):
    def __init__(self, df, split="train", dataset="VinDr"):
        self.df = df
        self.img_size = (1024, 1024)  # Default image size for ConvNeXt models
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dataset_path = (
            "/home/deniztemur/Dataset/vindrmammo_findings_dataset_cropped/"
        )
        self.dataset = dataset

        self.birads_map = self.birads_map = {
            label: idx for idx, label in enumerate(sorted(df["breast_birads"].unique()))
        }
        self.density_map = {
            label: idx
            for idx, label in enumerate(sorted(df["breast_density"].unique()))
        }

        all_findings = sorted(df["finding_categories"].unique())
        self.findings_map = {label: idx for idx, label in enumerate(all_findings)}
        self.num_findings_classes = len(all_findings)
        print(f"{self.birads_map=}")
        print(f"{self.density_map=}")
        print(f"{self.findings_map=}")

        self.split = split
        self.augment = (
            self._get_train_augmentation()
            if split == "train"
            else self._get_test_augmentation()
        )

    def _get_test_augmentation(self):
        target_h, target_w = self.img_size[0], self.img_size[1]
        return A.Compose(
            [
                A.LongestMaxSize(max_size=max(target_h, target_w)),
                A.PadIfNeeded(
                    min_height=target_h,
                    min_width=target_w,
                    border_mode=cv2.BORDER_CONSTANT,
                    position="top_left",
                ),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

    def _get_train_augmentation(self):
        # Determine the target dimensions from self.img_size
        target_h, target_w = self.img_size[0], self.img_size[1]
        return A.Compose(
            [
                A.LongestMaxSize(max_size=max(target_h, target_w)),
                A.PadIfNeeded(
                    min_height=target_h,
                    min_width=target_w,
                    border_mode=cv2.BORDER_CONSTANT,
                    position="top_left",
                ),
                # 3. Contrast Enhancement (Vital for seeing microcalcifications/masses)
                A.CLAHE(clip_limit=1.5, tile_grid_size=(8, 8), p=0.7),
                # 4. Spatial Augmentations
                # A.HorizontalFlip(p=0.5), # remove if standardizing laterality by flipping all R to L
                A.ShiftScaleRotate(
                    shift_limit=0.0625,
                    scale_limit=0.1,
                    rotate_limit=15,
                    border_mode=cv2.BORDER_CONSTANT,
                    p=0.5,
                ),
                # 5. Pixel Level Augmentations
                A.RandomGamma(gamma_limit=(80, 110), p=0.3),
                A.GaussNoise(p=0.3),
                # 6. Normalization and Tensor conversion
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        laterality = row["laterality"]
        if self.dataset == "VinDr":
            img_path = os.path.join(
                self.dataset_path, row["study_id"], row["image_id"] + ".png"
            )
            birads_label = self.birads_map.get(row["breast_birads"], -1)
            density_label = self.density_map.get(row["breast_density"], -1)
            findings_label = self.findings_map.get(row["finding_categories"], -1)

            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if laterality == "R":
                img = cv2.flip(img, 1)
            image = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

            augmented = self.augment(image=image)
            image = augmented["image"]
            birads_label = torch.tensor(birads_label, dtype=torch.long)
            density_label = torch.tensor(density_label, dtype=torch.long)
            findings_label = torch.tensor(findings_label, dtype=torch.long)

            label_dict = {
                "birads": birads_label,
                "density": density_label,
                "findings": findings_label,
            }

            # image = image.to(self.device)
            # label = label.to(self.device)

            return image, label_dict


"""
def collate_fn(batch):

    images = []
    targets_birads = []
    targets_density = []

    for img, target in batch:
        images.append(img)
        targets_birads.append(target["birads"])
        targets_density.append(target["density"])

    images = torch.stack(images, dim=0)
    targets = {
        "birads": torch.stack(targets_birads, dim=0),
        "density": torch.stack(targets_density, dim=0),
    }

    return images, targets
"""
