import argparse
from dataclasses import fields
from typing import Optional, get_args

from src.detection.config import DetectionConfig
from src.detection.engine import DetectionTrainer, seed_everything


def parse_config() -> tuple[DetectionConfig, argparse.Namespace]:
    parser = argparse.ArgumentParser(description="Train and evaluate a VinDr-Mammo lesion detector.")
    for field in fields(DetectionConfig):
        arg_type = _base_type(field.type)
        parser.add_argument(f"--{field.name}", type=arg_type, default=field.default)
    parser.add_argument("--test_only", action="store_true")
    args = parser.parse_args()
    config_values = {f.name: getattr(args, f.name) for f in fields(DetectionConfig)}
    return DetectionConfig(**config_values), args


def _base_type(annotation) -> type:
    if annotation is bool:
        return _parse_bool
    if annotation in (Optional[int], Optional[float], Optional[str]):
        return _optional(get_args(annotation)[0])
    return annotation


def _optional(inner: type):
    def parse(value: str):
        return None if value.lower() == "none" else inner(value)

    return parse


def _parse_bool(value: str) -> bool:
    if value.lower() not in ("true", "false"):
        raise argparse.ArgumentTypeError(f"expected true/false, got {value}")
    return value.lower() == "true"


def main() -> None:
    cfg, args = parse_config()
    seed_everything(cfg.seed)
    trainer = DetectionTrainer(cfg)
    if not args.test_only:
        trainer.fit()
    trainer.report("val", cfg.report_checkpoint)
    trainer.report("test", cfg.report_checkpoint)


if __name__ == "__main__":
    main()
