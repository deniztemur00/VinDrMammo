import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CLASS_SETS: dict[str, dict[str, str]] = {
    "mass_calc": {
        "Mass": "Mass",
        "Calcification": "Calcification",
        "Suspicious Calcification": "Calcification",
    },
    "four_class": {
        "Mass": "Mass",
        "Calcification": "Calcification",
        "Suspicious Calcification": "Calcification",
        "Asymmetry": "Asymmetry",
        "Focal Asymmetry": "Asymmetry",
        "Architectural Distortion": "Architectural Distortion",
    },
}


@dataclass
class DetectionConfig:
    run_name: str = "rtdetrv2_r50_mass_calc"
    csv_path: str = str(PROJECT_ROOT / "metadata/all_dataset_with_cropped_coords.csv")
    image_root: str = "/home/deniztemur/Dataset/vindrmammo_findings_dataset_cropped"
    output_dir: str = "/home/deniztemur/Results/Detection"
    class_set: str = "mass_calc"
    exclude_untargeted_only: bool = True
    val_datasets: str = "VinDr-Mammo"
    fold_reference_csv: Optional[str] = None

    canvas_height: int = 2048
    canvas_width: int = 1024
    val_fraction: float = 0.1
    neg_per_pos: float = 1.0

    model_name: str = "PekingU/rtdetr_v2_r50vd"
    backbone: str = "resnet50_coco"
    input_mode: str = "three_channel"
    freeze_backbone_bn: bool = True
    trainable_backbone_layers: int = 3
    drop_path_rate: float = 0.0
    pretrained_dir: str = "/home/deniztemur/Results/Detection/pretrained"
    epochs: int = 50
    batch_size: int = 4
    grad_accum_steps: int = 2
    optimizer: str = "adamw"
    momentum: float = 0.9
    lr: float = 1e-4
    backbone_lr_mult: float = 0.1
    weight_decay: float = 1e-4
    warmup_steps: int = 500
    min_lr_ratio: float = 0.01
    grad_clip: Optional[float] = 0.1
    ema_decay: float = 0.9995
    amp_dtype: str = "bfloat16"
    num_workers: int = 12

    select_metric: str = "map50"
    eval_every: int = 1
    resume: bool = False
    early_stop_patience: Optional[int] = 12
    report_checkpoint: str = "best"
    froc_iou: float = 0.3
    max_detections: int = 100
    nms_iou: Optional[float] = 0.5
    agnostic_nms_iou: Optional[float] = None

    seed: int = 3407
    limit_images: Optional[int] = None
    overfit_images: Optional[int] = None
    augment: bool = True
    max_steps_per_epoch: Optional[int] = None

    @property
    def class_map(self) -> dict[str, str]:
        return CLASS_SETS[self.class_set]

    @property
    def class_names(self) -> list[str]:
        return list(dict.fromkeys(self.class_map.values()))

    @property
    def canvas_hw(self) -> tuple[int, int]:
        return self.canvas_height, self.canvas_width

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))
