from dataclasses import dataclass
from pathlib import Path

from src.detection.prior_knowledge_detection.config import PriorDetectionConfig

FUSION_MODES = ("dense", "roi")
VIEW_SLOTS = ("L-CC", "L-MLO", "R-CC", "R-MLO")
IPSILATERAL = {0: 1, 1: 0, 2: 3, 3: 2}
CONTRALATERAL = {0: 2, 1: 3, 2: 0, 3: 1}
LANDMARKS_DIR = Path("/home/deniztemur/Results/FourViewPrior/landmarks")
SPACING_CSV = Path(__file__).resolve().parents[3] / "vindrmammo_voxel_info/voxel_spacing_per_image.csv"


@dataclass
class FourViewConfig(PriorDetectionConfig):
    output_dir: str = "/home/deniztemur/Results/FourViewPrior"
    fusion: bool = True
    fusion_mode: str = "roi"
    fusion_channels: int = 64
    radial_bin_mm: float = 4.0
    radial_max_mm: float = 240.0
    init_mu_mm: float = 6.0
    init_sigma_mm: float = 8.0
    init_nu: float = 3.0
    roi_dim: int = 256
    roi_loss_weight: float = 1.0
    contra_scale_mm: float = 20.0
    negative_study_ratio: float = 0.1
    eval_every: int = 10

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.fusion_mode not in FUSION_MODES:
            raise ValueError(f"fusion_mode must be one of {FUSION_MODES}, got {self.fusion_mode}")
