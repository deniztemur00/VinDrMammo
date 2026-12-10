from __future__ import annotations

import argparse

from src.detection.clinical_router.config import ClinicalRouterConfig
from src.detection.clinical_router.engine import ClinicalRouterTrainer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("overfit", "train"), default="overfit")
    parser.add_argument("--run_name", type=str, default="clinical_router_mt_trackA_fold0")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--overfit_images", type=int, default=100)
    parser.add_argument("--overfit_epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone_lr_mult", type=float, default=0.25)
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    cfg = ClinicalRouterConfig(
        run_name=args.run_name,
        fold=args.fold,
        epochs=args.epochs,
        lr=args.lr,
        backbone_lr_mult=args.backbone_lr_mult,
        resume=not args.no_resume,
    )
    trainer = ClinicalRouterTrainer(cfg)
    if args.mode == "overfit":
        trainer.run_overfit_gate(num_images=args.overfit_images, epochs=args.overfit_epochs)
    else:
        trainer.fit()


if __name__ == "__main__":
    main()
