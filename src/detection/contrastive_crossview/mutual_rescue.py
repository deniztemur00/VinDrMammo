import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment

from src.detection.contrastive_crossview.config import ContrastiveConfig
from src.detection.contrastive_crossview.evaluate import INNER_SPLITS, TOP_NEGATIVES, encode_boxes, fit_logistic, gap_model_from_other_folds
from src.detection.contrastive_crossview.matching import (
    LLR_CLIP, RULE_B, PairFeatureBuilder, add_geometry, breast_image_pairs, class_profiles, fold_froc, logit,
)
from src.detection.contrastive_crossview.model import CrossViewEncoder
from src.detection.contrastive_crossview.pooled import paired
from src.detection.contrastive_crossview.tables import lesion_table, load_candidates, positive_pairs, training_records
from src.detection.prior_knowledge_detection.compare import validation_set

BUDGETS = (0.5, 1.0)
ALPHAS = (2.0, 4.0, 6.0)
GAMMAS = (0.0, 0.5, 1.0)
ARMS = {"rule_B": RULE_B, "rule_B+encoder": [*RULE_B, "encoder_cosine"]}
BOTH_MISSED = "both views missed, box in both"


def pair_table(frame, base, lesions, fold_pairs, builder, inner_split, normal_breast) -> pd.DataFrame:
    hit = dict(zip(lesions.finding_id, base["hit_index"]))
    rows = [(hit[p.finding_id_cc], hit[p.finding_id_mlo], 1) for p in fold_pairs.itertuples()
            if hit.get(p.finding_id_cc, -1) >= 0 and hit.get(p.finding_id_mlo, -1) >= 0]
    scores = frame.score.to_numpy()
    for cc, mlo in breast_image_pairs(frame):
        if normal_breast[cc[0]]:
            top_cc, top_mlo = cc[np.argsort(-scores[cc])[:TOP_NEGATIVES]], mlo[np.argsort(-scores[mlo])[:TOP_NEGATIVES]]
            rows += [(a, b, 0) for a in top_cc for b in top_mlo]
    table = pd.DataFrame(rows, columns=["cc", "mlo", "true_pair"])
    table[builder.names] = np.stack([builder(np.array([a]), np.array([b]))[0, 0] for a, b in zip(table.cc, table.mlo)])
    table["split"] = frame.study_id.to_numpy()[table.cc].tolist()
    table["split"] = table.split.map(inner_split)
    return table


def gamma_lift(probabilities: np.ndarray, pairs: list, pair_llr, gamma: float) -> np.ndarray:
    weight = probabilities**gamma
    best, partner = np.full(len(probabilities), -np.inf), np.zeros(len(probabilities))
    for cc, mlo in pairs:
        llr = np.clip(pair_llr(cc, mlo), -LLR_CLIP, LLR_CLIP)
        utility = np.maximum(llr, 0.0) * weight[cc][:, None] * weight[mlo][None, :]
        rows, cols = linear_sum_assignment(-utility)
        keep = utility[rows, cols] > 0
        rows, cols = rows[keep], cols[keep]
        for own, own_rows, other_weight in ((cc, rows, weight[mlo][cols]), (mlo, cols, weight[cc][rows])):
            target = own[own_rows]
            better = llr[rows, cols] * other_weight > np.maximum(best[target], 0.0) * partner[target]
            best[target[better]], partner[target[better]] = llr[rows, cols][better], other_weight[better]
    return partner * np.maximum(np.where(np.isfinite(best), best, 0.0), 0.0)


def lesion_groups(lesions: pd.DataFrame, lesions_all: pd.DataFrame, fold_pairs: pd.DataFrame, base: dict) -> pd.Series:
    found = dict(zip(lesions.finding_id, base["detected@1.0"]))
    has_box = dict(zip(lesions.finding_id, np.isfinite(base["hit_score"])))
    partner = {**dict(zip(fold_pairs.finding_id_cc, fold_pairs.finding_id_mlo)), **dict(zip(fold_pairs.finding_id_mlo, fold_pairs.finding_id_cc))}
    pairing = lesions.finding_id.map(lesions_all.set_index("finding_id").pairing)
    groups = []
    for finding, kind in zip(lesions.finding_id, pairing):
        other = partner.get(finding)
        if found[finding]:
            groups.append("found by second look")
        elif other is None:
            groups.append(f"missed, {kind}")
        elif found.get(other):
            groups.append("missed, partner found")
        elif has_box[finding] and has_box.get(other):
            groups.append(BOTH_MISSED)
        else:
            groups.append("both views missed, a box missing")
    return pd.Series(groups, index=lesions.index)


def run_fold(run_dir: Path, checkpoint: str) -> None:
    cfg = ContrastiveConfig(**json.loads((run_dir / "config.json").read_text()))
    fold, out_dir = cfg.fold, run_dir / "mutual_rescue"
    out_dir.mkdir(exist_ok=True)
    images = training_records(cfg)
    meta = images.set_index("image_id")
    lesions_all = lesion_table(images)
    candidates = add_geometry(load_candidates(cfg, images).join(meta[["laterality", "view_position", "fold"]], on="image_id"))
    gap_model = gap_model_from_other_folds(cfg, candidates, lesions_all, images, fold)
    frame = candidates[candidates.fold == fold].reset_index(drop=True)
    gt, lesions, eval_images = validation_set(fold)
    lesions = lesions.reset_index(drop=True)
    fold_pairs = positive_pairs(lesions_all)
    fold_pairs = fold_pairs[fold_pairs.fold == fold]

    cache = out_dir / "candidate_embeddings.npz"
    if cache.exists():
        embedding = np.load(cache)["encoder"]
    else:
        model = CrossViewEncoder(cfg, pretrained=False).cuda().eval()
        model.load_state_dict(torch.load(run_dir / "models" / f"{checkpoint}.pt", map_location="cpu"))
        embedding = encode_boxes(cfg, meta, frame, {"encoder": model.embed})["encoder"]
        np.savez(cache, encoder=embedding, image_id=frame.image_id.to_numpy(), score=frame.score.to_numpy())
    base_logit = logit(frame.score.to_numpy())
    base = fold_froc(frame, base_logit, gt, lesions, len(eval_images), BUDGETS)
    builder = PairFeatureBuilder(frame, class_profiles(Path(cfg.candidate_run.format(fold)), frame), {"encoder": embedding}, gap_model)
    studies = np.random.default_rng(cfg.seed).permutation(np.sort(frame.study_id.unique()))
    inner_split = dict(zip(studies, np.arange(len(studies)) % INNER_SPLITS))
    positive_breasts = set(zip(meta.study_id[meta.is_positive], meta.laterality[meta.is_positive]))
    normal_breast = np.array([key not in positive_breasts for key in zip(frame.study_id, frame.laterality)])
    table = pair_table(frame, base, lesions, fold_pairs, builder, inner_split, normal_breast)

    split_of_row = frame.study_id.map(inner_split).to_numpy()
    pairs, probabilities = breast_image_pairs(frame), frame.score.to_numpy()
    outcomes, false_alarms_on_normals = {}, []
    on_normal_image = ~frame.image_id.map(meta.is_positive).to_numpy(bool)
    for arm, columns in ARMS.items():
        index = [builder.names.index(c) for c in columns]
        models = {s: fit_logistic(table[table.split != s], columns) for s in range(INNER_SPLITS)}
        pair_llr = lambda cc, mlo: models[split_of_row[cc[0]]].decision_function(
            builder(cc, mlo)[:, :, index].reshape(-1, len(index))).reshape(len(cc), len(mlo))
        for gamma in GAMMAS:
            unit = gamma_lift(probabilities, pairs, pair_llr, gamma)
            for alpha in ALPHAS:
                result = fold_froc(frame, base_logit + alpha * unit, gt, lesions, len(eval_images), BUDGETS)
                for budget in BUDGETS:
                    outcomes[f"{arm}|gamma{gamma}|alpha{alpha}@{budget}"] = result[f"detected@{budget}"]
                lifted = (alpha * unit > 0)
                false_alarms_on_normals.append({"arm": arm, "gamma": gamma, "alpha": alpha,
                                                "lifted_boxes_per_normal_image": lifted[on_normal_image].sum() / max(1, len(set(frame.image_id[on_normal_image])))})
    groups = lesion_groups(lesions, lesions_all, fold_pairs, base)
    out = lesions[["finding_id", "study_id", "lesion_type"]].assign(
        fold=fold, group=groups.to_numpy(), **{f"second_look@{b}": base[f"detected@{b}"] for b in BUDGETS})
    pd.concat([out, pd.DataFrame(outcomes)], axis=1).to_csv(out_dir / "lesion_outcomes.csv", index=False)
    pd.DataFrame(false_alarms_on_normals).to_csv(out_dir / "lifted_on_normal_images.csv", index=False)
    print(f"fold {fold}: {len(lesions)} lesions, groups {groups.value_counts().to_dict()}")
    print(pd.DataFrame(false_alarms_on_normals).round(3).to_string(index=False))


def nested(outcomes: pd.DataFrame, arm: str, budget: float, gammas: tuple) -> tuple[np.ndarray, list]:
    detected, chosen = np.zeros(len(outcomes), bool), []
    for fold in sorted(outcomes.fold.unique()):
        train, held = (outcomes.fold != fold).to_numpy(), (outcomes.fold == fold).to_numpy()
        best = max(((g, a) for g in gammas for a in ALPHAS), key=lambda ga: outcomes.loc[train, f"{arm}|gamma{ga[0]}|alpha{ga[1]}@1.0"].mean())
        detected[held] = outcomes.loc[held, f"{arm}|gamma{best[0]}|alpha{best[1]}@{budget}"].to_numpy()
        chosen.append(best)
    return detected, chosen


def pool(run_pattern: str) -> None:
    files = [Path(run_pattern.format(f)) / "mutual_rescue" / "lesion_outcomes.csv" for f in range(5)]
    outcomes = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)
    print(f"folds {sorted(outcomes.fold.unique())}, lesions {len(outcomes)}; groups {outcomes.group.value_counts().to_dict()}")
    variants = {f"{arm}, gamma fixed 1 (today's rule)": (arm, (1.0,)) for arm in ARMS} | {f"{arm}, gamma chosen": (arm, GAMMAS) for arm in ARMS}
    rows, nested_detected = [], {}
    for budget in BUDGETS:
        base = outcomes[f"second_look@{budget}"].to_numpy(bool)
        for name, (arm, gammas) in variants.items():
            detected, chosen = nested(outcomes, arm, budget, gammas)
            nested_detected[(name, budget)] = detected
            target = (outcomes.group == BOTH_MISSED).to_numpy()
            rows.append({"budget": budget, "comparison": f"{name} vs second look", "sens": round(detected.mean(), 4),
                         **paired(detected, base, outcomes.study_id),
                         f"found of {int(target.sum())} both-missed": int(detected[target].sum()), "chosen (gamma, alpha)": chosen})
        for new, old in (("rule_B+encoder, gamma chosen", "rule_B, gamma fixed 1 (today's rule)"),
                         ("rule_B+encoder, gamma chosen", "rule_B+encoder, gamma fixed 1 (today's rule)"),
                         ("rule_B, gamma chosen", "rule_B, gamma fixed 1 (today's rule)")):
            rows.append({"budget": budget, "comparison": f"{new} vs {old}",
                         **paired(nested_detected[(new, budget)], nested_detected[(old, budget)], outcomes.study_id)})
    with pd.option_context("display.width", 300, "display.max_colwidth", 200):
        print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Mutual rescue: let strong pair evidence lift weak partners (gamma < 1).")
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--checkpoint", default="best")
    parser.add_argument("--pool", action="store_true")
    parser.add_argument("--run_pattern", default="/home/deniztemur/Results/ContrastiveCrossView/contrastive_b5_fold{}")
    args = parser.parse_args()
    if args.pool:
        pool(args.run_pattern)
    else:
        run_fold(args.run_dir, args.checkpoint)


if __name__ == "__main__":
    main()
