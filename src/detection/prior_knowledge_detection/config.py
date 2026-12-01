from dataclasses import dataclass
from typing import Optional

from src.detection.config import PROJECT_ROOT, DetectionConfig

RETROAREOLAR, NO_MANS_LAND, MILKY_WAY, INNER_HALF = "retroareolar", "no-mans_land", "milky_way", "inner_half"
LEVERS = ("baseline", "zone_loss", "zone_seg")
ZONE_CLASSES = 5
IGNORE_ZONE = 255


@dataclass
class PriorDetectionConfig(DetectionConfig):
    lever: str = "baseline"
    fold: Optional[int] = None
    num_folds: int = 5

    findings_csv: str = str(PROJECT_ROOT / "export/fz_findings.csv")
    zone_assignment_csv: str = str(PROJECT_ROOT / "export/fz_zone_assignment.csv")
    retroareolar_weight: float = 2.0
    no_mans_land_weight: float = 1.0
    milky_way_weight: float = 1.0
    inner_half_weight: float = 1.0

    zone_mask_dir: str = str(PROJECT_ROOT / ".scratch/fz_inference_2026-09-19/predTs")
    zone_seg_weight: float = 1.0

    zone_copypaste_ratio: float = 0.0
    zone_copypaste_cache: Optional[str] = None
    zone_copypaste_zone_model: Optional[str] = None
    zone_copypaste_fz_prob: float = 0.5
    zone_copypaste_max_bg_diff: float = 25.0

    mil_loss_weight: float = 0.0
    mil_topk: int = 3
    mil_temp: float = 2.0
    birads2_mil_weight: float = 1.0
    birads2_sample_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.lever not in LEVERS:
            raise ValueError(f"lever must be one of {LEVERS}, got {self.lever}")

    @property
    def zone_loss_weights(self) -> dict[str, float]:
        return {
            RETROAREOLAR: self.retroareolar_weight, NO_MANS_LAND: self.no_mans_land_weight,
            MILKY_WAY: self.milky_way_weight, INNER_HALF: self.inner_half_weight,
        }
