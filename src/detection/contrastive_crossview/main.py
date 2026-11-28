import argparse
from dataclasses import fields

from src.detection.contrastive_crossview.config import ContrastiveConfig
from src.detection.contrastive_crossview.engine import ContrastiveTrainer
from src.detection.engine import seed_everything
from src.detection.main import _base_type


def parse_config() -> ContrastiveConfig:
    parser = argparse.ArgumentParser(description="Train the contrastive CC<->MLO lesion encoder with fold k held out.")
    for field in fields(ContrastiveConfig):
        parser.add_argument(f"--{field.name}", type=_base_type(field.type), default=field.default)
    args = parser.parse_args()
    return ContrastiveConfig(**{f.name: getattr(args, f.name) for f in fields(ContrastiveConfig)})


def main() -> None:
    cfg = parse_config()
    seed_everything(cfg.seed)
    ContrastiveTrainer(cfg).fit()


if __name__ == "__main__":
    main()
