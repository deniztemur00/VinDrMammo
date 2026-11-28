import argparse
from dataclasses import fields

from src.detection.engine import seed_everything
from src.detection.main import _base_type
from src.detection.second_look.config import SecondLookConfig
from src.detection.second_look.engine import SecondLookTrainer


def parse_config() -> SecondLookConfig:
    parser = argparse.ArgumentParser(description="Train the second-look detector; evaluates on the held-out fold only.")
    for field in fields(SecondLookConfig):
        parser.add_argument(f"--{field.name}", type=_base_type(field.type), default=field.default)
    args = parser.parse_args()
    return SecondLookConfig(**{f.name: getattr(args, f.name) for f in fields(SecondLookConfig)})


def main() -> None:
    cfg = parse_config()
    seed_everything(cfg.seed)
    trainer = SecondLookTrainer(cfg)
    trainer.fit()
    trainer.report("val", cfg.report_checkpoint)


if __name__ == "__main__":
    main()
