from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from common import TABLES, get_logger


SCORE_FILES = {
    "entropy_yearly": "ability_scores_entropy_yearly.csv",
    "entropy_global": "ability_scores_entropy_global.csv",
    "critic": "ability_scores_critic.csv",
    "cv": "ability_scores_cv.csv",
    "equal": "ability_scores_equal.csv",
    "pca": "ability_scores_pca.csv",
}


def main() -> None:
    logger = get_logger("weight_robustness.log")
    scores = {k: pd.read_csv(TABLES / v) for k, v in SCORE_FILES.items()}
    years = sorted(set(scores["entropy_yearly"]["year"]))
    spearman_rows = []
    kendall_rows = []
    w_rows = []
    summary_rows = []

    long_avg = {k: v.groupby("region", as_index=False)["composite_score"].mean() for k, v in scores.items()}
    for a, b in itertools.combinations(scores.keys(), 2):
        merged = long_avg[a].merge(long_avg[b], on="region", suffixes=("_a", "_b"))
        sp = stats.spearmanr(merged["composite_score_a"], merged["composite_score_b"], nan_policy="omit")
        kt = stats.kendalltau(merged["composite_score_a"], merged["composite_score_b"], nan_policy="omit")
        spearman_rows.append({"period": "long_run_avg", "method_a": a, "method_b": b, "spearman": sp.statistic})
        kendall_rows.append({"period": "long_run_avg", "method_a": a, "method_b": b, "kendall_tau": kt.statistic})

    for year in years:
        rank_mat = []
        top_sets = {}
        for method, df in scores.items():
            sub = df[df["year"] == year].copy()
            sub["rank"] = sub["composite_score"].rank(ascending=False, method="average")
            rank_mat.append(sub.sort_values("region")["rank"].to_numpy())
            top_sets[method] = set(sub.nlargest(5, "composite_score")["region"])
        rank_arr = np.vstack(rank_mat)
        n, m = rank_arr.shape[1], rank_arr.shape[0]
        s = ((rank_arr.sum(axis=0) - rank_arr.sum() / n) ** 2).sum()
        kendall_w = 12 * s / (m**2 * (n**3 - n)) if n > 1 else np.nan
        w_rows.append({"year": year, "kendall_w": kendall_w})
        overlap = len(set.intersection(*top_sets.values())) if top_sets else 0
        summary_rows.append({"year": year, "stable_top5_overlap_count": overlap, "methods_compared": len(top_sets)})

        for a, b in itertools.combinations(scores.keys(), 2):
            pa = scores[a][scores[a]["year"] == year][["region", "composite_score"]]
            pb = scores[b][scores[b]["year"] == year][["region", "composite_score"]]
            merged = pa.merge(pb, on="region", suffixes=("_a", "_b"))
            sp = stats.spearmanr(merged["composite_score_a"], merged["composite_score_b"], nan_policy="omit")
            kt = stats.kendalltau(merged["composite_score_a"], merged["composite_score_b"], nan_policy="omit")
            spearman_rows.append({"period": year, "method_a": a, "method_b": b, "spearman": sp.statistic})
            kendall_rows.append({"period": year, "method_a": a, "method_b": b, "kendall_tau": kt.statistic})

    pd.DataFrame(spearman_rows).to_csv(TABLES / "weight_spearman_matrix.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(kendall_rows).to_csv(TABLES / "weight_kendall_matrix.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(w_rows).to_csv(TABLES / "kendall_w_by_year.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary_rows).to_csv(TABLES / "ranking_robustness_summary.csv", index=False, encoding="utf-8-sig")
    logger.info("Weight robustness completed")


if __name__ == "__main__":
    main()

