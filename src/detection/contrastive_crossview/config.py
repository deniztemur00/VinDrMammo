import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

from src.detection.config import PROJECT_ROOT


@dataclass
class ContrastiveConfig:
    run_name: str = "contrastive_b5_fold0"
    output_dir: str = "/home/deniztemur/Results/ContrastiveCrossView"
    fold: int = 0
    num_folds: int = 5
    seed: int = 3407
    resume: bool = False

    csv_path: str = str(PROJECT_ROOT / "metadata/all_dataset_with_cropped_coords.csv")
    image_root: str = "/home/deniztemur/Dataset/vindrmammo_findings_dataset_cropped"
    spacing_csv: str = str(PROJECT_ROOT / "vindrmammo_voxel_info/voxel_spacing_per_image.csv")
    pretrained_dir: str = "/home/deniztemur/Results/Detection/pretrained"
    candidate_run: str = "/home/deniztemur/Results/PriorKnowledge/second_look_b5_s2e5_e40_fold{}"
    agnostic_nms_iou: float = 0.3

    crop_size: int = 384
    crop_context: float = 2.0
    min_crop_mm: float = 10.0
    jitter_shift: float = 0.15
    jitter_scale: float = 1.25
    rotation_deg: float = 10.0
    intensity_jitter: float = 0.1
    tissue_threshold: int = 10

    pairs_per_batch: int = 8
    normals_per_batch: int = 4
    hard_pool: int = 10
    hard_per_view: int = 3
    normal_per_view: int = 4
    tissue_per_view: int = 1
    inner_val_fraction: float = 0.1
    val_normal_breasts: int = 200
    val_candidates_per_view: int = 5
    limit_pairs: Optional[int] = None

    trainable_stages: int = 1
    head_hidden: int = 512
    embed_dim: int = 128
    head_dropout: float = 0.2
    init_logit_scale: float = 10.0
    init_logit_bias: float = -6.0
    grad_checkpointing: bool = True

    epochs: int = 40
    backbone_lr: float = 3e-5
    head_lr: float = 1e-3
    weight_decay: float = 0.05
    warmup_steps: int = 100
    min_lr_ratio: float = 0.01
    select_metric: str = "val/pair_auc"
    amp_dtype: str = "bfloat16"
    num_workers: int = 12
    eval_batch: int = 64

    @property
    def run_dir(self) -> Path:
        return Path(self.output_dir) / self.run_name

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2))
