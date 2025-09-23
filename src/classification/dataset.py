import pandas as pd
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
import torch
import os
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2  # Import cv2 for border_mode constant


class MammoDataset(Dataset):
    def __init__(
        self, df, preprocessing_cfg=None, split="train", transform=None, dataset="VinDr"
    ):
        self.df = df
        self.img_size = (512, 512)  # Default image size for ConvNeXt models
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dataset_path = (
            "/home/deniztemur/Dataset/vindrmammo_findings_dataset_cropped/"
        )
        self.dataset = dataset
        if self.dataset == "VinDr":
            self.birads_map = self.birads_map = {
                label: idx
                for idx, label in enumerate(sorted(df["breast_birads"].unique()))
            }
            self.density_map = {
                label: idx
                for idx, label in enumerate(sorted(df["breast_density"].unique()))
            }

        if self.dataset == "CMMD":
            self.cmmd_density_map = {
                label: idx
                for idx, label in enumerate(sorted(df["density_label"].unique()))
            }
        self.cfg = preprocessing_cfg or self._get_default_preprocessing_cfg()
        self.transform = transform or self._get_default_transform()
        self.split = split
        self.augment = (
            self._get_train_augmentation()
            if split == "train"
            else self._get_test_augmentation()
        )

    def _get_test_augmentation(self):
        return A.Compose(
            [
                A.Resize(512, 512),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

    def _get_train_augmentation(self):
        return A.Compose(
            [
                # More robust spatial augmentations
                A.HorizontalFlip(p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.05,
                    scale_limit=0.05,
                    rotate_limit=10,
                    p=0.5,
                    border_mode=0,
                ),
                A.Affine(
                    scale=(0.95, 1.05),  # scaling between 95% and 105%
                    translate_percent=(-0.05, 0.05),  # translation within ±5%
                    rotate=(-10, 10),  # rotation within ±10 degrees
                    p=1.0,  # always apply affine
                ),
                A.Resize(self.img_size[0], self.img_size[1]),
                A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
                ToTensorV2(),
            ]
        )

    def _get_default_preprocessing_cfg(self):
        return {
            "denoise": "gaussian",  # Options: 'gaussian', 'median', None
            "contrast": "clahe",  # Options: 'clahe', 'hist_eq', None
            "sharpen": True,  # Boolean
        }

    def _get_default_transform(self):
        return transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self):
        return len(self.df)

    def apply_preprocessing(self, image):
        # Convert PIL to numpy
        img = np.array(image)

        # Denoising
        if self.cfg.get("denoise") == "gaussian":
            img = cv2.GaussianBlur(img, (5, 5), 0)
        elif self.cfg.get("denoise") == "median":
            img = cv2.medianBlur(img, 5)

        # Contrast Enhancement
        if self.cfg.get("contrast") == "clahe":
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            img = clahe.apply(img)
        elif self.cfg.get("contrast") == "hist_eq":
            img = cv2.equalizeHist(img)

        # Sharpening
        if self.cfg.get("sharpen", False):
            kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
            img = cv2.filter2D(img, -1, kernel)

        return Image.fromarray(img)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        if self.dataset == "VinDr":
            img_path = os.path.join(
                self.dataset_path, row["study_id"], row["image_id"] + ".png"
            )
            birads_label = self.birads_map.get(row["breast_birads"], -1)
            density_label = self.density_map.get(
                row["breast_density"], -1
            )  # for density

            img = Image.open(img_path).convert("L")  # Mammograms are grayscale
            img = np.array(img)
            image = np.stack([img, img, img], axis=-1)
            # image = self.apply_preprocessing(image)

            # image = self.transform(image)
            # image = np.array(image)

            image = self.augment(image=image)["image"]
            birads_label = torch.tensor(birads_label, dtype=torch.long)
            density_label = torch.tensor(density_label, dtype=torch.long)
            label_dict = {
                "birads": birads_label,
                "density": density_label,
            }

            # image = image.to(self.device)
            # label = label.to(self.device)

            return image, label_dict

        elif self.dataset == "CMMD":
            img_path = row["image_paths"]

            img = Image.open(img_path).convert("L")  # Mammograms are grayscale
            img = np.array(img)
            image = np.stack([img, img, img], axis=-1)
            image = self.augment(image=image)["image"]

            label_val = 0.0 if row["label"] == "Benign" else 1.0
            binary_label = torch.tensor([label_val], dtype=torch.float)
            density_label = torch.tensor(
                self.cmmd_density_map.get(row["density_label"], -1), dtype=torch.long
            )
            if density_label is None:
                print(
                    f"WARNING: Invalid density label {row['density_label']} at index {idx}"
                )
                density_label = -1
            label = {
                "binary": binary_label,
                "density": density_label,
            }

            return image, label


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
