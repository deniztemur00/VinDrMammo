import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from src.detection.contrastive_crossview.config import ContrastiveConfig
from src.detection.contrastive_crossview.crops import crop_window, cut_crop, load_view, mirror_boxes
from src.detection.contrastive_crossview.matching import (
    RULE_B, PairFeatureBuilder, add_geometry, breast_image_pairs, class_profiles, fit_gap_model, fold_froc,
    gap_llr, logit, matched_lift,
)
from src.detection.contrastive_crossview.model import CrossViewEncoder
from src.detection.contrastive_crossview.tables import lesion_table, load_candidates, positive_pairs, training_records
from src.detection.prior_knowledge_detection.compare import validation_set
from src.detection.zone_analysis import BOX_COLUMNS

BUDGETS = (0.5, 1.0)
ALPHAS = (2.0, 4.0, 6.0)
INNER_SPLITS = 5
TOP_NEGATIVES = 5
BOOTSTRAPS = 1000
IMAGES_PER_BATCH = 4
EMBEDDINGS = ("encoder", "mammo_clip")
FEATURES = [*RULE_B, *(f"{name}_cosine" for name in EMBEDDINGS)]
ARMS = {"rule_B": RULE_B, **{f"rule_B+{name}": [*RULE_B, f"{name}_cosine"] for name in EMBEDDINGS}}


class BoxCropDataset(Dataset):
    def __init__(self, cfg: ContrastiveConfig, requests: list[tuple[str, np.ndarray]], images: pd.DataFrame) -> None:
        self.cfg, self.requests, self.images = cfg, requests, images

    def __len__(self) -> int:
        return len(self.requests)

    def __getitem__(self, index: int) -> tuple[np.ndarray, int]:
        image_id, boxes = self.requests[index]
        meta = self.images.loc[image_id]
        image = load_view(self.cfg.image_root, meta.study_id, image_id, meta.laterality)
        windows = [crop_window(b, meta.mm_per_px, self.cfg.crop_context, self.cfg.min_crop_mm)
                   for b in mirror_boxes(boxes, image.shape[1], meta.laterality)]
        return np.stack([cut_crop(image, w, self.cfg.crop_size) for w in windows]), int(meta.view_position == "MLO")


def collate_requests(items: list) -> tuple[torch.Tensor, torch.Tensor]:
    crops = np.concatenate([c for c, _ in items])
    views = np.concatenate([np.full(len(c), v) for c, v in items])
    return torch.from_numpy(crops)[:, None], torch.from_numpy(views)


@torch.no_grad()
def encode_boxes(cfg: ContrastiveConfig, images: pd.DataFrame, frame: pd.DataFrame, encoders: dict) -> dict[str, np.ndarray]:
    groups = list(frame.groupby("image_id", sort=False).indices.items())
    requests = [(image_id, frame.iloc[index][BOX_COLUMNS].to_numpy(np.float32)) for image_id, index in groups]
    order = np.concatenate([index for _, index in groups])
    loader = DataLoader(BoxCropDataset(cfg, requests, images), batch_size=IMAGES_PER_BATCH, num_workers=cfg.num_workers,
                        collate_fn=collate_requests)
    parts = {name: [] for name in encoders}
    for crops, views in loader:
        crops, views = crops.cuda(non_blocking=True), views.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for name, encode in encoders.items():
                parts[name].append(encode(crops, views).float().cpu().numpy())
    out = {}
    for name, chunks in parts.items():
        values = np.zeros((len(frame), chunks[0].shape[1]), np.float32)
        values[order] = np.concatenate(chunks)
        out[name] = values
    return out


def centred_unit(values: np.ndarray, mean: np.ndarray) -> np.ndarray:
    centred = values - mean
    return centred / np.maximum(np.linalg.norm(centred, axis=1, keepdims=True), 1e-6)


def auc_with_ci(labels: np.ndarray, scores: np.ndarray, groups: np.ndarray, reference: np.ndarray | None = None) -> dict:
    point = roc_auc_score(labels, scores) - (roc_auc_score(labels, reference) if reference is not None else 0.0)
    rng = np.random.default_rng(3407)
    index_by_group = pd.Series(np.arange(len(labels))).groupby(groups).indices
    names, values = list(index_by_group), []
    for _ in range(BOOTSTRAPS):
        index = np.concatenate([index_by_group[g] for g in rng.choice(names, len(names))])
        if labels[index].min() == labels[index].max():
            continue
        value = roc_auc_score(labels[index], scores[index])
        values.append(value - roc_auc_score(labels[index], reference[index]) if reference is not None else value)
    low, high = np.percentile(values, [2.5, 97.5])
    return {"value": round(point, 4), "ci_low": round(low, 4), "ci_high": round(high, 4)}


def same_breast_negatives(frame: pd.DataFrame, fold_pairs: pd.DataFrame) -> list[tuple[int, np.ndarray]]:
    top = frame[~frame.on_lesion].sort_values("score", ascending=False).groupby("image_id").head(TOP_NEGATIVES)
    rows_by_image = {image_id: group.index.to_numpy() for image_id, group in top.groupby("image_id")}
    n, out = len(fold_pairs), []
    for row, pair in enumerate(fold_pairs.itertuples()):
        for own, partner_image in ((row, pair.image_id_mlo), (n + row, pair.image_id_cc)):
            if partner_image in rows_by_image:
                out.append((own, rows_by_image[partner_image]))
    return out


def gap_model_from_other_folds(cfg, candidates, lesions_all, images, fold) -> dict:
    pairs = positive_pairs(lesions_all)
    pairs = pairs[pairs.fold != fold]
    boxes = pd.DataFrame(np.r_[np.stack(pairs.cc_box), np.stack(pairs.mlo_box)], columns=BOX_COLUMNS)
    boxes["image_id"] = np.r_[pairs.image_id_cc, pairs.image_id_mlo]
    r = add_geometry(boxes).r_mm.to_numpy()
    true_gaps = r[:len(pairs)] - r[len(pairs):]
    positive_breasts = set(zip(images.study_id[images.is_positive], images.laterality[images.is_positive]))
    other = candidates[(candidates.fold != fold)]
    other = other[[key not in positive_breasts for key in zip(other.study_id, other.laterality)]].reset_index(drop=True)
    r_other = other.r_mm.to_numpy()
    background = [(r_other[cc][:, None] - r_other[mlo][None, :]).ravel() for cc, mlo in breast_image_pairs(other)]
    return fit_gap_model(true_gaps, np.concatenate(background))


def pair_table(frame, base, lesions, fold_pairs, builder, inner_split, normal_breast) -> pd.DataFrame:
    hit = dict(zip(lesions.finding_id, base["hit_index"]))
    rows = []
    for pair in fold_pairs.itertuples():
        cc, mlo = hit.get(pair.finding_id_cc, -1), hit.get(pair.finding_id_mlo, -1)
        if cc >= 0 and mlo >= 0:
            rows.append((cc, mlo, 1, pair.study_id))
    scores = frame.score.to_numpy()
    for cc, mlo in breast_image_pairs(frame):
        if normal_breast[cc[0]]:
            top_cc, top_mlo = cc[np.argsort(-scores[cc])[:TOP_NEGATIVES]], mlo[np.argsort(-scores[mlo])[:TOP_NEGATIVES]]
            rows += [(a, b, 0, frame.study_id[a]) for a in top_cc for b in top_mlo]
    table = pd.DataFrame(rows, columns=["cc", "mlo", "true_pair", "study_id"])
    table[FEATURES] = np.stack([builder(np.array([a]), np.array([b]))[0, 0] for a, b in zip(table.cc, table.mlo)])
    table["split"] = table.study_id.map(inner_split)
    return table


def fit_logistic(rows: pd.DataFrame, columns: list[str]):
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=3000))
    return model.fit(rows[columns].to_numpy(), rows.true_pair.to_numpy())


def gate_one(table: pd.DataFrame) -> pd.DataFrame:
    scores = {name: np.zeros(len(table)) for name in ARMS}
    for split in range(INNER_SPLITS):
        held = (table.split == split).to_numpy()
        for name, columns in ARMS.items():
            scores[name][held] = fit_logistic(table[~held], columns).decision_function(table.loc[held, columns].to_numpy())
    labels, groups = table.true_pair.to_numpy(), table.study_id.to_numpy()
    rows = [{"pair model": f"{name} similarity alone", **auc_with_ci(labels, table[f"{name}_cosine"].to_numpy(), groups)} for name in EMBEDDINGS]
    rows += [{"pair model": name, **auc_with_ci(labels, scores[name], groups)} for name in ARMS]
    rows += [{"pair model": f"rule_B+{name} minus rule_B", **auc_with_ci(labels, scores[f"rule_B+{name}"], groups, scores["rule_B"])} for name in EMBEDDINGS]
    rows.append({"pair model": "rule_B+encoder minus rule_B+mammo_clip",
                 **auc_with_ci(labels, scores["rule_B+encoder"], groups, scores["rule_B+mammo_clip"])})
    return pd.DataFrame(rows)


def gate_two(frame, base_logit, table, builder, inner_split, gt, lesions, num_images) -> pd.DataFrame:
    split_of_row = frame.study_id.map(inner_split).to_numpy()
    probabilities = frame.score.to_numpy()
    pairs = breast_image_pairs(frame)
    outcomes = {}
    for name, columns in ARMS.items():
        index = [FEATURES.index(c) for c in columns]
        models = {s: fit_logistic(table[table.split != s], columns) for s in range(INNER_SPLITS)}
        pair_llr = lambda cc, mlo: models[split_of_row[cc[0]]].decision_function(
            builder(cc, mlo)[:, :, index].reshape(-1, len(index))).reshape(len(cc), len(mlo))
        unit = matched_lift(probabilities, pairs, pair_llr)
        for alpha in ALPHAS:
            result = fold_froc(frame, base_logit + alpha * unit, gt, lesions, num_images, BUDGETS)
            for budget in BUDGETS:
                outcomes[f"{name}|alpha{alpha}@{budget}"] = result[f"detected@{budget}"]
    return pd.DataFrame(outcomes)


def gate_two_summary(outcomes: pd.DataFrame, base: dict) -> pd.DataFrame:
    rows = []
    for alpha in ALPHAS:
        for budget in BUDGETS:
            reference = outcomes[f"rule_B|alpha{alpha}@{budget}"]
            row = {"alpha": alpha, "budget": budget, "second_look": base[f"detected@{budget}"].mean(), "rule_B": reference.mean()}
            for name in EMBEDDINGS:
                arm = outcomes[f"rule_B+{name}|alpha{alpha}@{budget}"]
                gained, lost = int((arm & ~reference).sum()), int((~arm & reference).sum())
                row |= {f"rule_B+{name}": arm.mean(), f"{name}_vs_rule_B": f"{100 * (arm.mean() - reference.mean()):+.2f} ({gained}/{lost})"}
            rows.append(row)
    return pd.DataFrame(rows).round(4)


def main() -> None:
    parser = argparse.ArgumentParser(description="Gates 1 and 2 of the contrastive cross-view encoder on its held-out fold.")
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--limit_studies", type=int, default=None)
    args = parser.parse_args()
    cfg = ContrastiveConfig(**json.loads((args.run_dir / "config.json").read_text()))
    fold, out_dir = cfg.fold, args.run_dir / "gates"
    out_dir.mkdir(exist_ok=True)

    images = training_records(cfg)
    meta = images.set_index("image_id")
    lesions_all = lesion_table(images)
    candidates = load_candidates(cfg, images).join(meta[["study_id", "laterality", "view_position", "fold"]], on="image_id", rsuffix="_meta")
    candidates = add_geometry(candidates.drop(columns=["study_id_meta"], errors="ignore"))
    gap_model = gap_model_from_other_folds(cfg, candidates, lesions_all, images, fold)

    gt, lesions, eval_images = validation_set(fold)
    fold_pairs = positive_pairs(lesions_all)
    fold_pairs = fold_pairs[fold_pairs.fold == fold]
    frame = candidates[candidates.fold == fold]
    if args.limit_studies:
        studies = set(np.random.default_rng(cfg.seed).choice(sorted(set(meta.study_id[meta.fold == fold])), args.limit_studies, replace=False))
        studies |= set(fold_pairs.study_id[:args.limit_studies // 4])
        frame, fold_pairs = frame[frame.study_id.isin(studies)], fold_pairs[fold_pairs.study_id.isin(studies)]
        keep_images = set(meta.index[meta.study_id.isin(studies)])
        gt, lesions = gt[gt.image_id.isin(keep_images)], lesions[lesions.study_id.isin(studies)]
        eval_images = [i for i in eval_images if i in keep_images]
    frame = frame.reset_index(drop=True)
    lesions = lesions.reset_index(drop=True)
    print(f"fold {fold}: {len(frame)} candidates on {len(eval_images)} images, {len(lesions)} lesions, {len(fold_pairs)} one-to-one pairs", flush=True)

    model = CrossViewEncoder(cfg, pretrained=False).cuda().eval()
    model.load_state_dict(torch.load(args.run_dir / "models" / f"{args.checkpoint}.pt", map_location="cpu"))
    reference = CrossViewEncoder(cfg, pretrained=True).cuda().eval()
    encoders = {"encoder": model.embed, "mammo_clip": lambda crops, views: reference.features(crops)}
    embeddings = encode_boxes(cfg, meta, frame, encoders)
    candidate_mean = embeddings["mammo_clip"].mean(axis=0)
    embeddings["mammo_clip"] = centred_unit(embeddings["mammo_clip"], candidate_mean)

    lesion_boxes = pd.DataFrame(np.r_[np.stack(fold_pairs.cc_box), np.stack(fold_pairs.mlo_box)], columns=BOX_COLUMNS)
    lesion_boxes["image_id"] = np.r_[fold_pairs.image_id_cc, fold_pairs.image_id_mlo]
    lesion_codes = encode_boxes(cfg, meta, lesion_boxes, encoders)
    n = len(fold_pairs)
    lesion_codes["mammo_clip"] = centred_unit(lesion_codes["mammo_clip"], candidate_mean)
    same_breast = same_breast_negatives(frame, fold_pairs)
    identity_rows = []
    for name in EMBEDDINGS:
        values = lesion_codes[name]
        similarity = values[:n] @ values[n:].T
        labels = np.eye(n, dtype=bool)
        true_pairs = similarity[labels]
        ring = np.concatenate([values[i] @ embeddings[name][neg].T for i, neg in same_breast]) if same_breast else np.zeros(0)
        identity_rows.append({
            "features": name, "vs_other_patient_lesion_auc": round(roc_auc_score(labels.ravel(), similarity.ravel()), 4),
            "vs_same_breast_false_alarm_auc": round(roc_auc_score(np.r_[np.ones(n), np.zeros(len(ring))], np.r_[true_pairs, ring]), 4),
            "median_true_pair": round(float(np.median(true_pairs)), 3), "median_other_lesion": round(float(np.median(similarity[~labels])), 3),
            "median_same_breast_false_alarm": round(float(np.median(ring)), 3) if len(ring) else np.nan})
    identity = pd.DataFrame(identity_rows)
    print(f"\n== GATE 1a: does it recognise the SAME lesion? ({n} fold-{fold} pairs, ground-truth crops; false alarms = top-{TOP_NEGATIVES} "
          f"candidates of the partner image, {sum(len(neg) for _, neg in same_breast)} in total) ==\n{identity.to_string(index=False)}")

    base_logit = logit(frame.score.to_numpy())
    base = fold_froc(frame, base_logit, gt, lesions, len(eval_images), BUDGETS)
    builder = PairFeatureBuilder(frame, class_profiles(Path(cfg.candidate_run.format(fold)), frame), embeddings, gap_model)
    fold_studies = np.sort(frame.study_id.unique())
    shuffled = np.random.default_rng(cfg.seed).permutation(fold_studies)
    inner_split = dict(zip(shuffled, np.arange(len(shuffled)) % INNER_SPLITS))
    positive_breasts = set(zip(meta.study_id[meta.is_positive], meta.laterality[meta.is_positive]))
    normal_breast = np.array([key not in positive_breasts for key in zip(frame.study_id, frame.laterality)])
    table = pair_table(frame, base, lesions, fold_pairs, builder, inner_split, normal_breast)
    gate1 = gate_one(table)
    print(f"\n== GATE 1b: true lesion pair ({int(table.true_pair.sum())}) vs confident false-alarm pair ({int((table.true_pair == 0).sum())}), "
          f"study-grouped {INNER_SPLITS}-fold inside fold {fold} ==\n{gate1.to_string(index=False)}", flush=True)

    outcomes = gate_two(frame, base_logit, table, builder, inner_split, gt, lesions, len(eval_images))
    summary = gate_two_summary(outcomes, base)
    print(f"\n== GATE 2: found lesions on fold {fold} (2 input views), second look -> rule B -> rule B + encoder ==\n{summary.to_string(index=False)}")

    lesion_out = lesions[["finding_id", "study_id", "lesion_type"]].assign(
        fold=fold, pairing=lesions.finding_id.map(lesions_all.set_index("finding_id").pairing),
        **{f"second_look@{b}": base[f"detected@{b}"] for b in BUDGETS})
    pd.concat([lesion_out, outcomes], axis=1).to_csv(out_dir / "lesion_outcomes.csv", index=False)
    identity.to_csv(out_dir / "gate1a_identity.csv", index=False)
    gate1.to_csv(out_dir / "gate1b_pair_auc.csv", index=False)
    summary.to_csv(out_dir / "gate2_froc.csv", index=False)
    gains = gate1.set_index("pair model")
    passed = gains.loc["rule_B+encoder minus rule_B", "ci_low"] > 0 and gains.loc["rule_B+encoder minus rule_B+mammo_clip", "value"] > 0
    print(f"\nGATE 1 on fold {fold}: {'PASSED' if passed else 'NOT PASSED'} (pair-AUC gain over rule B with CI above 0, and above untrained "
          f"Mammo-CLIP); gate 2 is judged on the 5 pooled folds (pooled.py)")


if __name__ == "__main__":
    main()
