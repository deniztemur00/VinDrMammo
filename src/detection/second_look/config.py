from dataclasses import dataclass
from typing import Optional

from src.detection.config import PROJECT_ROOT
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig


@dataclass
class SecondLookConfig(PriorDetectionConfig):
    run_name: str = "second_look_b5_e40_fold0"
    output_dir: str = "/home/deniztemur/Results/PriorKnowledge"
    class_set: str = "four_class"
    model_name: str = "torchvision/retinanet_resnet50_fpn_v2"
    fold: Optional[int] = 0
    epochs: int = 40
    optimizer: str = "sgd"
    lr: float = 0.005
    backbone_lr_mult: float = 1.0
    grad_clip: Optional[float] = None
    early_stop_patience: Optional[int] = None
    report_checkpoint: str = "last"

    spacing_csv: str = str(PROJECT_ROOT / "vindrmammo_voxel_info/voxel_spacing_per_image.csv")
    proposal_nms_iou: float = 0.3
    crop_size: int = 384
    crop_context: float = 2.0
    min_crop_mm: float = 10.0

    rois_per_image: int = 8
    jitter_per_gt: int = 2
    max_positives: int = 4
    hard_negatives_positive_image: int = 2
    hard_negatives_normal_image: int = 4
    hard_pool: int = 16
    jitter_shift: float = 0.2
    jitter_scale: float = 1.25
    positive_iou: float = 0.5
    negative_iou: float = 0.3
    tissue_threshold: int = 10
    tissue_stride: int = 8

    stage2_epochs: Optional[int] = None
    stage2_lr: float = 1e-4
    stage2_weight_decay: float = 1e-4
    stage2_dropout: float = 0.2
    stage2_drop_path: float = 0.0
    stage2_label_smoothing: float = 0.0
    stage2_grad_checkpointing: bool = True
    stage2_loss_weight: float = 1.0
    stage1_fusion_weight: float = 0.5
    inference_crop_chunk: int = 128
    normal_mining: float = 0.0
