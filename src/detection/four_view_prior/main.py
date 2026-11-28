import argparse
from dataclasses import fields

from src.detection.engine import seed_everything
from src.detection.four_view_prior.config import FourViewConfig
from src.detection.four_view_prior.engine import FourViewTrainer
from src.detection.main import _base_type


def parse_config() -> FourViewConfig:
    parser = argparse.ArgumentParser(description="Train a four-view RetinaNet; evaluates the held-out fold only.")
    for field in fields(FourViewConfig):
        parser.add_argument(f"--{field.name}", type=_base_type(field.type), default=field.default)
    args = parser.parse_args()
    return FourViewConfig(**{f.name: getattr(args, f.name) for f in fields(FourViewConfig)})


def main() -> None:
    cfg = parse_config()
    if cfg.fold is None:
        raise ValueError("four-view runs are paired with the OOF baseline: pass --fold")
    seed_everything(cfg.seed)
    trainer = FourViewTrainer(cfg)
    trainer.fit()
    trainer.report("val")


if __name__ == "__main__":
    main()
