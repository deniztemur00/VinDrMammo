import argparse
from dataclasses import fields

from src.detection.engine import seed_everything
from src.detection.main import _base_type
from src.detection.prior_knowledge_detection.config import PriorDetectionConfig
from src.detection.prior_knowledge_detection.engine import PriorDetectionTrainer


def parse_config() -> PriorDetectionConfig:
    parser = argparse.ArgumentParser(description="Train a prior-knowledge detector; evaluates on val only (test is locked).")
    for field in fields(PriorDetectionConfig):
        parser.add_argument(f"--{field.name}", type=_base_type(field.type), default=field.default)
    args = parser.parse_args()
    return PriorDetectionConfig(**{f.name: getattr(args, f.name) for f in fields(PriorDetectionConfig)})


def main() -> None:
    cfg = parse_config()
    seed_everything(cfg.seed)
    trainer = PriorDetectionTrainer(cfg)
    trainer.fit()
    trainer.report("val", cfg.report_checkpoint)


if __name__ == "__main__":
    main()
