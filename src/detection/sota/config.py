import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from src.detection.config import CLASS_SETS, PROJECT_ROOT


@dataclass
class SotaConfig:
    run_name: str = "dual_context_stage2_rtdetrv2_e8_fold0"
    csv_path: str = str(PROJECT_ROOT / "metadata/all_dataset_with_cropped_coords.csv")
    image_root: str = "/home/deniztemur/Dataset/vindrmammo_findings_dataset_cropped"
    spacing_csv: str = str(PROJECT_ROOT / "vindrmammo_voxel_info/voxel_spacing_per_image.csv")
    output_dir: str = "/home/deniztemur/Results/PriorKnowledge"
    pretrained_dir: str = "/home/deniztemur/Results/Detection/pretrained"
    stage1_checkpoint: str = "/home/deniztemur/Results/PriorKnowledge/rtdetrv2_r50_four_class_e24_fold0/models/last"
    proposals_cache: Optional[str] = None

    class_set: str = "four_class"
    fold: int = 0
    num_folds: int = 5
    seed: int = 3407
    fold_reference_csv: Optional[str] = None

    stage1_model_name: str = "PekingU/rtdetr_v2_r50vd"
    stage1_input_mode: str = "three_channel"
    canvas_height: int = 2048
    canvas_width: int = 1024
    proposal_nms_iou: float = 0.3
    proposals_top_k: int = 30

    crop_size: int = 384
    tight_context: float = 1.5
    tight_min_mm: float = 10.0
    wide_context: float = 3.5
    wide_min_mm: float = 40.0

    freeze_backbone_bn: bool = True
    grad_checkpointing: bool = True
    drop_path_rate: float = 0.2
    dropout: float = 0.3
    fusion_dim: int = 512

    epochs: int = 8
    eval_every: int = 2
    batch_size: int = 4
    grad_accum_steps: int = 2
    lr: float = 1e-4
    backbone_lr_mult: float = 0.25
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    ema_ramp_steps: int = 500
    amp_dtype: str = "bfloat16"
    num_workers: int = 8

    neg_per_pos: float = 2.0
    birads2_sample_weight: float = 2.0
    birads2_obj_weight: float = 1.5
    cls_loss_weight: float = 0.5
    obj_label_smoothing: float = 0.02
    cls_label_smoothing: float = 0.05
    max_positives_per_image: int = 4
    hard_negatives_positive_image: int = 2
    hard_negatives_normal_image: int = 4
    rois_positive_image: int = 8
    rois_normal_image: int = 6
    hard_pool: int = 16
    positive_iou: float = 0.5
    negative_iou: float = 0.3
    multilabel_iou: float = 0.4

    stage1_fusion_weight: float = 0.5
    cls_fusion_mode: str = "logit"
    cls_logit_weight: float = 0.5
    inference_crop_chunk: int = 96
    resume: bool = True
    report_checkpoint: str = "last"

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

    @property
    def proposals_path(self) -> Path:
        if self.proposals_cache:
            return Path(self.proposals_cache)
        return self.run_dir / f"proposals_fold{self.fold}.pt"

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "SotaConfig":
        return cls(**json.loads(path.read_text()))
