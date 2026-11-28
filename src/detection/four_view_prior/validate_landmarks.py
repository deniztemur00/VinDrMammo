import numpy as np
import pandas as pd

from src.detection.four_view_prior.landmarks import OUTPUT_DIR
from src.detection.prior_knowledge_detection.cross_view import OUTPUT_DIR as ZONE_NIPPLE_DIR
from src.detection.prior_knowledge_detection.cross_view import load_manifest


def zone_nipples_in_crop_frame() -> pd.DataFrame:
    manifest = load_manifest()
    nipples = pd.read_csv(ZONE_NIPPLE_DIR / "nipple_points.csv", index_col="image_id").join(manifest)
    x = nipples.nipple_x / nipples.scale
    nipples["zone_x"] = np.where(nipples.flipped, nipples.crop_width - x, x)
    nipples["zone_y"] = nipples.nipple_y / nipples.scale
    return nipples[["zone_x", "zone_y", "imager_pixel_spacing_row_mm"]].dropna()


def agreement(view: str, reference: pd.DataFrame) -> pd.DataFrame:
    landmarks = pd.read_csv(OUTPUT_DIR / f"{view.lower()}_landmarks.csv", index_col="image_id")
    joined = landmarks[landmarks.detected].join(reference, how="inner")
    error_mm = np.hypot(joined.nipple_x - joined.zone_x, joined.nipple_y - joined.zone_y) * joined.imager_pixel_spacing_row_mm
    percentiles = np.percentile(error_mm, [50, 75, 90, 95])
    return pd.DataFrame([{
        "view": view, "images": len(landmarks), "detected": int(landmarks.detected.sum()), "compared": len(joined),
        "median_mm": percentiles[0], "p75_mm": percentiles[1], "p90_mm": percentiles[2], "p95_mm": percentiles[3],
        "within_10mm": float((error_mm <= 10).mean()), "within_20mm": float((error_mm <= 20).mean()),
    }])


def main() -> None:
    reference = zone_nipples_in_crop_frame()
    table = pd.concat([agreement(view, reference) for view in ("MLO", "CC")], ignore_index=True)
    table.to_csv(OUTPUT_DIR / "nipple_agreement_vs_zone_masks.csv", index=False)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(table)


if __name__ == "__main__":
    main()
