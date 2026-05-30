from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LinearRegression

from common import ABILITY_SCORE_FILES, TABLES, get_logger, load_ability_scores, load_trade_panel


OUTCOMES = ["trade_total", "export", "import"]
KEY_YEARS = [2004, 2013, 2020, 2023]
DIM_COLS = ["gateway", "transport", "commerce", "processing", "resource", "policy"]


def main():
    logger = get_logger("contribution_matrix.log")
    trade = load_trade_panel()
    all_contrib = {k: [] for k in OUTCOMES}
    all_strength = {k: [] for k in OUTCOMES}
    bootstrap_rows = []
    class_rows = []
    transition_rows = []

    for method in ABILITY_SCORE_FILES:
        score = load_ability_scores(method)
        df = trade.merge(score, on=["region", "year"], how="left")
        for outcome in OUTCOMES:
            strength_df, boot_df = compute_driving_strength(df, outcome, method)
            all_strength[outcome].append(strength_df)
            bootstrap_rows.append(boot_df)
            contrib_df = compute_contribution(df, strength_df, outcome, method)
            all_contrib[outcome].append(contrib_df)
            class_df = classify_dimension_types(contrib_df, method, outcome)
            class_rows.append(class_df)
            transition_rows.append(build_transition(class_df, method, outcome))
            logger.info("Built contribution matrix for %s / %s", method, outcome)

    pd.concat(all_contrib["trade_total"], ignore_index=True).to_csv(TABLES / "contribution_total.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_contrib["export"], ignore_index=True).to_csv(TABLES / "contribution_export.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_contrib["import"], ignore_index=True).to_csv(TABLES / "contribution_import.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_strength["trade_total"], ignore_index=True).to_csv(TABLES / "driving_strength_total.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_strength["export"], ignore_index=True).to_csv(TABLES / "driving_strength_export.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_strength["import"], ignore_index=True).to_csv(TABLES / "driving_strength_import.csv", index=False, encoding="utf-8-sig")
    pd.concat(bootstrap_rows, ignore_index=True).to_csv(TABLES / "bootstrap_ci_driving_strength.csv", index=False, encoding="utf-8-sig")
    pd.concat(class_rows, ignore_index=True).to_csv(TABLES / "dimension_type_classification.csv", index=False, encoding="utf-8-sig")
    pd.concat(transition_rows, ignore_index=True).to_csv(TABLES / "type_transition_key_years.csv", index=False, encoding="utf-8-sig")
    logger.info("Contribution matrix module completed")


def compute_driving_strength(df: pd.DataFrame, outcome: str, method: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    boot_rows = []
    for region in sorted(df["region"].dropna().unique()):
        sub = df[df["region"] == region].copy()
        y = pd.to_numeric(sub[outcome], errors="coerce")
        for dim in DIM_COLS:
            x = pd.to_numeric(sub[dim], errors="coerce")
            tmp = pd.DataFrame({"x": x, "y": y}).dropna()
            if len(tmp) < 5:
                linear_beta = pearson = spearman = nonneg = np.nan
                ci_low = ci_high = np.nan
            else:
                linear_beta = LinearRegression().fit(tmp[["x"]], tmp["y"]).coef_[0]
                pearson = stats.pearsonr(tmp["x"], tmp["y"]).statistic if tmp["x"].nunique() > 1 else 0.0
                spearman = stats.spearmanr(tmp["x"], tmp["y"]).statistic if tmp["x"].nunique() > 1 else 0.0
                vals = np.array([max(linear_beta, 0), max(pearson, 0), max(spearman, 0)])
                nonneg = vals.mean()
                ci_low, ci_high = bootstrap_corr_ci(tmp["x"].to_numpy(), tmp["y"].to_numpy())
            rows.append(
                {
                    "score_method": method,
                    "outcome": outcome,
                    "region": region,
                    "dimension": dim,
                    "linear_beta": linear_beta,
                    "pearson_corr": pearson,
                    "spearman_corr": spearman,
                    "nonnegative_combo": nonneg,
                }
            )
            boot_rows.append(
                {
                    "score_method": method,
                    "outcome": outcome,
                    "region": region,
                    "dimension": dim,
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                }
            )
    strength = pd.DataFrame(rows)
    metric_cols = ["linear_beta", "pearson_corr", "spearman_corr", "nonnegative_combo"]
    for col in metric_cols:
        pos = strength[col].clip(lower=0)
        strength[f"{col}_norm"] = pos / pos.groupby(strength["dimension"]).transform(lambda s: s.max() if s.max() not in [0, np.nan] else 1)
    strength["normalized_driving_strength"] = strength[[f"{c}_norm" for c in metric_cols]].mean(axis=1)
    return strength, pd.DataFrame(boot_rows)


def bootstrap_corr_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 300) -> tuple[float, float]:
    if len(x) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(0)
    vals = []
    idx = np.arange(len(x))
    for _ in range(n_boot):
        boot = rng.choice(idx, size=len(idx), replace=True)
        xb = x[boot]
        yb = y[boot]
        if np.unique(xb).size <= 1:
            continue
        vals.append(stats.pearsonr(xb, yb).statistic)
    if not vals:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def compute_contribution(df: pd.DataFrame, strength_df: pd.DataFrame, outcome: str, method: str) -> pd.DataFrame:
    records = []
    for year, sub in df.groupby("year"):
        for dim in DIM_COLS:
            vals = pd.to_numeric(sub[dim], errors="coerce")
            vmin, vmax = vals.min(), vals.max()
            if pd.isna(vmin) or pd.isna(vmax) or vmax == vmin:
                rel = pd.Series(0.0, index=sub.index)
            else:
                rel = (vals - vmin) / (vmax - vmin)
            tmp = sub[["region", "year", dim]].copy()
            tmp["relative_competitiveness"] = rel.values
            tmp["dimension"] = dim
            merged = tmp.merge(
                strength_df[(strength_df["score_method"] == method) & (strength_df["outcome"] == outcome)][["region", "dimension", "normalized_driving_strength"]],
                on=["region", "dimension"],
                how="left",
            )
            merged["contribution"] = merged["relative_competitiveness"] * merged["normalized_driving_strength"]
            merged["score_method"] = method
            merged["outcome"] = outcome
            merged = merged.rename(columns={dim: "ability_score"})
            records.append(merged[["score_method", "outcome", "region", "year", "dimension", "ability_score", "relative_competitiveness", "normalized_driving_strength", "contribution"]])
    return pd.concat(records, ignore_index=True)


def classify_dimension_types(contrib_df: pd.DataFrame, method: str, outcome: str) -> pd.DataFrame:
    rows = []
    for (year, dim), sub in contrib_df.groupby(["year", "dimension"]):
        med_ability = sub["ability_score"].median()
        med_contrib = sub["contribution"].median()
        for _, row in sub.iterrows():
            high_a = row["ability_score"] >= med_ability
            high_c = row["contribution"] >= med_contrib
            if high_a and high_c:
                label = "王牌维度"
            elif high_a and not high_c:
                label = "优势闲置维度"
            elif (not high_a) and high_c:
                label = "生存支柱维度"
            else:
                label = "边缘维度"
            rows.append(
                {
                    "score_method": method,
                    "outcome": outcome,
                    "region": row["region"],
                    "year": year,
                    "dimension": dim,
                    "type_label": label,
                    "ability_score": row["ability_score"],
                    "contribution": row["contribution"],
                }
            )
    return pd.DataFrame(rows)


def build_transition(class_df: pd.DataFrame, method: str, outcome: str) -> pd.DataFrame:
    rows = []
    sub = class_df[class_df["year"].isin(KEY_YEARS)].copy()
    for (region, dim), grp in sub.groupby(["region", "dimension"]):
        grp = grp.sort_values("year")
        seq = " -> ".join(f"{int(r.year)}:{r.type_label}" for r in grp.itertuples())
        rows.append({"score_method": method, "outcome": outcome, "region": region, "dimension": dim, "transition": seq})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
