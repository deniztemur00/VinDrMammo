import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.detection.contrastive_crossview.evaluate import ALPHAS, ARMS, BUDGETS
from src.detection.zone_analysis import study_resampling_weights


def nested_detected(outcomes: pd.DataFrame, arm: str, budget: float) -> tuple[np.ndarray, list[float]]:
    detected, chosen = np.zeros(len(outcomes), bool), []
    for fold in sorted(outcomes.fold.unique()):
        train, held = (outcomes.fold != fold).to_numpy(), (outcomes.fold == fold).to_numpy()
        best = max(ALPHAS, key=lambda a: outcomes.loc[train, f"{arm}|alpha{a}@1.0"].mean())
        detected[held] = outcomes.loc[held, f"{arm}|alpha{best}@{budget}"].to_numpy()
        chosen.append(best)
    return detected, chosen


def paired(new: np.ndarray, old: np.ndarray, studies: pd.Series) -> dict:
    weights, names = study_resampling_weights(studies)
    index = names.get_indexer(studies)
    counts = weights @ np.bincount(index, minlength=len(names))
    delta = weights @ np.bincount(index, weights=new.astype(float) - old.astype(float), minlength=len(names))
    low, high = np.percentile(delta / counts, [2.5, 97.5])
    gained, lost = int((new & ~old).sum()), int((~new & old).sum())
    return {"diff_pts": round(100 * (new.mean() - old.mean()), 2), "ci_pts": f"[{100 * low:+.1f}, {100 * high:+.1f}]",
            "gained/lost": f"{gained}/{lost}", "mcnemar_p": float(f"{stats.binomtest(gained, gained + lost).pvalue:.2g}") if gained + lost else 1.0}


def main() -> None:
    parser = argparse.ArgumentParser(description="Pool the 5 held-out folds of the contrastive cross-view gates.")
    parser.add_argument("--run_pattern", default="/home/deniztemur/Results/ContrastiveCrossView/contrastive_b5_fold{}")
    args = parser.parse_args()
    runs = [Path(args.run_pattern.format(f)) for f in range(5)]
    outcomes = pd.concat([pd.read_csv(r / "gates" / "lesion_outcomes.csv") for r in runs if (r / "gates" / "lesion_outcomes.csv").exists()], ignore_index=True)
    print(f"folds {sorted(outcomes.fold.unique())}, lesions {len(outcomes)}")
    gate1 = pd.concat([pd.read_csv(r / "gates" / "gate1b_pair_auc.csv").assign(fold=i) for i, r in enumerate(runs) if (r / "gates").exists()])
    identity = pd.concat([pd.read_csv(r / "gates" / "gate1a_identity.csv").assign(fold=i) for i, r in enumerate(runs) if (r / "gates").exists()])
    print("\n== gate 1a per fold ==\n", identity.pivot(index="fold", columns="features",
          values=["vs_other_patient_lesion_auc", "vs_same_breast_false_alarm_auc"]).to_string())
    print("\n== gate 1b per fold ==\n", gate1.pivot(index="fold", columns="pair model", values="value").to_string())
    rows = []
    for budget in BUDGETS:
        base = outcomes[f"second_look@{budget}"].to_numpy(bool)
        nested = {arm: nested_detected(outcomes, arm, budget) for arm in ARMS}
        for arm, (detected, chosen) in nested.items():
            rows.append({"budget": budget, "comparison": f"{arm} vs second look", "sens": round(detected.mean(), 4), "alpha_per_fold": chosen,
                         **paired(detected, base, outcomes.study_id)})
        for arm, reference in (("rule_B+encoder", "rule_B"), ("rule_B+mammo_clip", "rule_B"), ("rule_B+encoder", "rule_B+mammo_clip")):
            rows.append({"budget": budget, "comparison": f"{arm} vs {reference}", "sens": round(nested[arm][0].mean(), 4),
                         **paired(nested[arm][0], nested[reference][0], outcomes.study_id)})
    print("\n== GATE 2 pooled (alpha chosen on the other folds by sens@1; study bootstrap) ==\n", pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
