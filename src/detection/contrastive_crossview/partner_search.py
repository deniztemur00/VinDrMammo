import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader

from src.detection.contrastive_crossview.config import ContrastiveConfig
from src.detection.contrastive_crossview.evaluate import BoxCropDataset, collate_requests, gap_model_from_other_folds
from src.detection.contrastive_crossview.matching import add_geometry, fold_froc, logit
from src.detection.contrastive_crossview.model import CrossViewEncoder
from src.detection.four_view_prior.data import load_nipples
from src.detection.contrastive_crossview.tables import lesion_table, load_candidates, positive_pairs, training_records
from src.detection.prior_knowledge_detection.compare import validation_set
from src.detection.zone_analysis import BOX_COLUMNS, threshold_at_fp_rate

BAND_QUANTILES = (0.05, 0.95)
OTHER_VIEW = {"CC": "MLO", "MLO": "CC"}
FEATURE_NAMES = ("encoder", "mammo_clip")
COST_QUANTILES = (0.5, 0.75, 0.9, 0.95, 0.99)


@torch.no_grad()
def encode(cfg, meta, frame, encoders, device, num_workers) -> dict[str, np.ndarray]:
    groups = list(frame.groupby("image_id", sort=False).indices.items())
    requests = [(image_id, frame.iloc[index][BOX_COLUMNS].to_numpy(np.float32)) for image_id, index in groups]
    order = np.concatenate([index for _, index in groups])
    loader = DataLoader(BoxCropDataset(cfg, requests, meta), batch_size=2, num_workers=num_workers, collate_fn=collate_requests)
    parts = {name: [] for name in encoders}
    for crops, views in loader:
        for crop_chunk, view_chunk in zip(crops.split(cfg.eval_batch), views.split(cfg.eval_batch)):
            crop_chunk, view_chunk = crop_chunk.to(device), view_chunk.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                for name, function in encoders.items():
                    parts[name].append(function(crop_chunk, view_chunk).float().cpu().numpy())
    out = {}
    for name, chunks in parts.items():
        values = np.zeros((len(frame), chunks[0].shape[1]), np.float32)
        values[order] = np.concatenate(chunks)
        out[name] = values
    return out


def band_for(query_r: float, query_view: str, t_params: tuple) -> tuple[float, float]:
    low, high = stats.t.ppf(BAND_QUANTILES, *t_params)
    return (query_r - high, query_r - low) if query_view == "CC" else (query_r + low, query_r + high)


def search_windows(cfg, image_row: pd.Series, nipple: pd.Series, band: tuple[float, float], side_mm: float, stride_mm: float) -> np.ndarray:
    image = cv2.imread(str(Path(cfg.image_root) / image_row.study_id / f"{image_row.name}.png"), cv2.IMREAD_GRAYSCALE)
    spacing = nipple.spacing_mm
    stride = max(1, int(round(stride_mm / spacing)))
    ys, xs = np.mgrid[stride // 2:image.shape[0]:stride, stride // 2:image.shape[1]:stride]
    xs, ys = xs.ravel(), ys.ravel()
    r = np.hypot(xs - nipple.nipple_x, ys - nipple.nipple_y) * spacing
    keep = (image[ys, xs] > cfg.tissue_threshold) & (r >= band[0]) & (r <= band[1])
    half = side_mm / spacing / 2
    return np.stack([xs[keep] - half, ys[keep] - half, xs[keep] + half, ys[keep] + half], axis=1).astype(np.float32)


def build_searches(frame, base, lesions, fold_pairs, meta, threshold, false_alarm_queries, rng) -> pd.DataFrame:
    found = dict(zip(lesions.finding_id, base["detected@1.0"]))
    hit = dict(zip(lesions.finding_id, base["hit_index"]))
    has_box = dict(zip(lesions.finding_id, np.isfinite(base["hit_score"])))
    searches = []
    for pair in fold_pairs.itertuples():
        for query_id, target_id, target_image, target_box in (
            (pair.finding_id_cc, pair.finding_id_mlo, pair.image_id_mlo, pair.mlo_box),
            (pair.finding_id_mlo, pair.finding_id_cc, pair.image_id_cc, pair.cc_box),
        ):
            if found.get(query_id) and not found.get(target_id, True):
                searches.append({"kind": "missed lesion, partner found", "query": hit[query_id], "target_image": target_image,
                                 "target_box": target_box, "target_has_box": has_box[target_id],
                                 "lesion_type": pair.lesion_type_cc})
    scores = logit(frame.score.to_numpy())
    confident = np.flatnonzero((scores >= threshold) & ~base["is_tp"] & ~frame.on_lesion.to_numpy())
    first_image = meta.reset_index().drop_duplicates(["study_id", "laterality", "view_position"]).set_index(
        ["study_id", "laterality", "view_position"]).image_id
    for query in rng.choice(confident, min(false_alarm_queries, len(confident)), replace=False):
        row = frame.iloc[query]
        target = first_image.get((row.study_id, row.laterality, OTHER_VIEW[row.view_position]))
        if target is not None:
            searches.append({"kind": "confident false alarm", "query": int(query), "target_image": target,
                             "target_box": None, "target_has_box": False, "lesion_type": None})
    return pd.DataFrame(searches)


def main() -> None:
    parser = argparse.ArgumentParser(description="Partner-search ceiling: retrieve a missed lesion from its detected partner in the other view.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--stride_mm", type=float, default=4.0)
    parser.add_argument("--false_alarm_queries", type=int, default=200)
    parser.add_argument("--max_searches", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    cfg = ContrastiveConfig(**json.loads((args.run_dir / "config.json").read_text()))
    fold, device, rng = cfg.fold, torch.device(args.device), np.random.default_rng(cfg.seed)
    out_dir = args.run_dir / "partner_search"
    out_dir.mkdir(exist_ok=True)

    images = training_records(cfg)
    meta = images.set_index("image_id")
    lesions_all = lesion_table(images)
    candidates = load_candidates(cfg, images).join(meta[["laterality", "view_position", "fold"]], on="image_id")
    candidates = add_geometry(candidates)
    t_params = gap_model_from_other_folds(cfg, candidates, lesions_all, images, fold)["t"]
    frame = candidates[candidates.fold == fold].reset_index(drop=True)
    gt, lesions, eval_images = validation_set(fold)
    base = fold_froc(frame, logit(frame.score.to_numpy()), gt, lesions, len(eval_images), (0.5, 1.0))
    threshold = threshold_at_fp_rate(logit(frame.score.to_numpy()), base["is_tp"], len(eval_images), 1.0)
    fold_pairs = positive_pairs(lesions_all)
    fold_pairs = fold_pairs[fold_pairs.fold == fold]
    searches = build_searches(frame, base, lesions, fold_pairs, meta, threshold, args.false_alarm_queries, rng)
    if args.max_searches:
        searches = searches.groupby("kind", group_keys=False).head(args.max_searches // 2).reset_index(drop=True)
    nipples = load_nipples().reindex(searches.target_image.to_numpy()).reset_index(drop=True)

    windows, kept = [], []
    for index, search in searches.iterrows():
        query, nipple = frame.iloc[search.query], nipples.iloc[index]
        if not np.isfinite(query.r_mm) or not np.isfinite(nipple.nipple_x):
            continue
        side_mm = max(query.crp_xmax - query.crp_xmin, query.crp_ymax - query.crp_ymin) * query.spacing_mm
        boxes = search_windows(cfg, meta.loc[search.target_image], nipple, band_for(query.r_mm, query.view_position, t_params), side_mm, args.stride_mm)
        if len(boxes):
            windows.append(pd.DataFrame(boxes, columns=BOX_COLUMNS).assign(image_id=search.target_image, search=index))
            kept.append(index)
    windows = pd.concat(windows, ignore_index=True)
    searches = searches.loc[kept]
    print(f"fold {fold}: {int((searches.kind != 'confident false alarm').sum())} missed lesions with a found partner, "
          f"{int((searches.kind == 'confident false alarm').sum())} false-alarm queries, {len(windows)} search windows "
          f"(median {int(windows.groupby('search').size().median())} per search), band {BAND_QUANTILES} of the Student-t", flush=True)

    model = CrossViewEncoder(cfg, pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(args.run_dir / "models" / f"{args.checkpoint}.pt", map_location="cpu"))
    reference = CrossViewEncoder(cfg, pretrained=True).to(device).eval()
    encoders = {"encoder": model.embed, "mammo_clip": lambda crops, views: reference.features(crops)}
    workers = cfg.num_workers if device.type == "cuda" else 4
    queries = frame.iloc[searches["query"].to_numpy()][["image_id", *BOX_COLUMNS]].reset_index(drop=True)
    query_codes = encode(cfg, meta, queries, encoders, device, workers)
    window_codes = encode(cfg, meta, windows, encoders, device, workers)
    centre = np.concatenate([query_codes["mammo_clip"], window_codes["mammo_clip"]]).mean(axis=0)
    for codes in (query_codes, window_codes):
        values = codes["mammo_clip"] - centre
        codes["mammo_clip"] = values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-6)

    rows = []
    centres_x = ((windows.crp_xmin + windows.crp_xmax) / 2).to_numpy()
    centres_y = ((windows.crp_ymin + windows.crp_ymax) / 2).to_numpy()
    by_search = windows.groupby("search").indices
    for position, (index, search) in enumerate(searches.iterrows()):
        own = by_search[index]
        hit = np.zeros(len(own), bool)
        if search.target_box is not None:
            box = search.target_box
            hit = (centres_x[own] >= box[0]) & (centres_x[own] <= box[2]) & (centres_y[own] >= box[1]) & (centres_y[own] <= box[3])
        row = {"search": index, "kind": search.kind, "lesion_type": search.lesion_type, "target_has_box": search.target_has_box,
               "windows": len(own), "chance_hit": hit.mean()}
        for name in FEATURE_NAMES:
            similarity = window_codes[name][own] @ query_codes[name][position]
            order = np.argsort(-similarity)
            first = np.flatnonzero(hit[order])
            row |= {f"{name}_best": similarity.max(), f"{name}_hit@1": bool(hit[order[0]]), f"{name}_hit@3": bool(hit[order[:3]].any()),
                    f"{name}_rank": int(first[0]) + 1 if len(first) else np.nan}
        rows.append(row)
    result = pd.DataFrame(rows)
    result.to_csv(out_dir / "searches.csv", index=False)

    lesion_rows = result[result.kind != "confident false alarm"]
    false_rows = result[result.kind == "confident false alarm"]
    summary = [{"set": f"missed lesions with found partner (n={len(lesion_rows)})", "chance_hit@1": lesion_rows.chance_hit.mean(),
                **{f"{name}_{k}": lesion_rows[f"{name}_{k}"].mean() for name in FEATURE_NAMES for k in ("hit@1", "hit@3")},
                **{f"{name}_median_rank": lesion_rows[f"{name}_rank"].median() for name in FEATURE_NAMES}}]
    for has_box, label in ((True, "of these: had a low-ranked box"), (False, "of these: no candidate at all")):
        part = lesion_rows[lesion_rows.target_has_box == has_box]
        summary.append({"set": f"{label} (n={len(part)})", "chance_hit@1": part.chance_hit.mean(),
                        **{f"{name}_{k}": part[f"{name}_{k}"].mean() for name in FEATURE_NAMES for k in ("hit@1", "hit@3")}})
    print("\n== RETRIEVAL: does the best-matching window land on the missed lesion? ==\n", pd.DataFrame(summary).round(3).to_string(index=False))

    confident_per_image = float(((logit(frame.score.to_numpy()) >= threshold) & ~base["is_tp"]).sum()) / len(eval_images)
    cost = []
    for name in FEATURE_NAMES:
        for q in COST_QUANTILES:
            tau = np.quantile(false_rows[f"{name}_best"], q)
            recovered = int((lesion_rows[f"{name}_hit@1"] & (lesion_rows[f"{name}_best"] >= tau)).sum())
            wrong = int((~lesion_rows[f"{name}_hit@1"] & (lesion_rows[f"{name}_best"] >= tau)).sum())
            added = (1 - q) * confident_per_image + wrong / len(eval_images)
            cost.append({"features": name, "tau = false-alarm quantile": q, "lesions recovered": recovered,
                         "new candidates on false alarms per image": round(added, 3)})
    slope = (base["detected@1.0"].mean() - base["detected@0.5"].mean()) / 0.5
    cost = pd.DataFrame(cost)
    cost["lesions lost to the extra budget (FROC slope)"] = (slope * cost["new candidates on false alarms per image"] * len(lesions)).round(1)
    print(f"\n== COST (optimistic: every recovered lesion assumed to cross the threshold; FROC slope {slope:.3f} per FP/img, "
          f"{len(lesions)} lesions, {confident_per_image:.2f} confident false alarms per image) ==\n{cost.to_string(index=False)}")
    cost.to_csv(out_dir / "cost.csv", index=False)


if __name__ == "__main__":
    main()
