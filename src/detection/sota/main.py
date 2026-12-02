import argparse
from dataclasses import fields
from pathlib import Path

import torch

from src.detection.engine import seed_everything
from src.detection.main import _base_type
from src.detection.sota.config import SotaConfig
from src.detection.sota.engine import DualContextTrainer
from src.detection.sota.proposals import extract_or_load_fold_proposals


def parse_args() -> tuple[str, Path | None, SotaConfig]:
    parser = argparse.ArgumentParser(description="SOTA Track-1 RT-DETRv2 + Dual-Context Mammo-CLIP B5 Stage-2 pipeline.")
    parser.add_argument("--mode", choices=["extract", "overfit", "train", "eval"], default="train")
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    for field in fields(SotaConfig):
        parser.add_argument(f"--{field.name}", type=_base_type(field.type), default=field.default)
    args = parser.parse_args()
    cfg = SotaConfig(**{f.name: getattr(args, f.name) for f in fields(SotaConfig)})
    return args.mode, args.checkpoint_dir, cfg


def main() -> None:
    mode, checkpoint_dir, cfg = parse_args()
    seed_everything(cfg.seed)
    if mode == "extract":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        extract_or_load_fold_proposals(cfg, device)
        return
    trainer = DualContextTrainer(cfg)
    if mode == "overfit":
        trainer.run_overfit_gate()
    elif mode == "train":
        trainer.fit()
    elif mode == "eval":
        ckpt = checkpoint_dir or (cfg.run_dir / "models" / cfg.report_checkpoint)
        trainer.evaluate_checkpoint(ckpt)


if __name__ == "__main__":
    main()
