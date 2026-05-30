from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from common import ABILITY_SCORE_FILES, MODELS, TABLES, get_logger, load_ability_scores, load_trade_panel


DIM_COLS = ["gateway", "transport", "commerce", "processing", "resource", "policy"]
OUTCOMES = ["ln_trade_total", "ln_export", "ln_import"]


def main():
    logger = get_logger("panel_models.log")
    trade = load_trade_panel()
    results_rows = []
    hausman_rows = []
    lag_rows = []
    robust_rows = []
    latex_lines = []

    sheet_map = {}
    for method in ABILITY_SCORE_FILES:
        score = load_ability_scores(method)
        df = trade.merge(score, on=["region", "year"], how="left")
        df = df.sort_values(["region", "year"]).reset_index(drop=True)
        for l in [1, 2]:
            for dim in DIM_COLS:
                df[f"{dim}_lag{l}"] = df.groupby("region")[dim].shift(l)

        method_sheet_rows = []
        for outcome in OUTCOMES:
            base_specs = build_sample_specs(df)
            for sample_name, sample_df in base_specs.items():
                for model_name, formula in build_formulas(outcome).items():
                    res = fit_model(sample_df, formula, model_name)
                    if res is None:
                        logger.warning("Failed %s %s %s", method, outcome, model_name)
                        continue
                    row = {"score_method": method, "outcome": outcome, "sample": sample_name, "model": model_name, **res}
                    results_rows.append(row)
                    method_sheet_rows.append(row)
                hausman_rows.append(run_hausman_proxy(sample_df, outcome, method, sample_name))
            for lag in [1, 2]:
                res = fit_model(df, build_lag_formula(outcome, lag), f"lag{lag}")
                if res is not None:
                    lag_rows.append({"score_method": method, "outcome": outcome, "lag": lag, **res})
        sheet_map[method] = pd.DataFrame(method_sheet_rows)

    results_df = pd.DataFrame(results_rows)
    with pd.ExcelWriter(TABLES / "panel_regression_results.xlsx") as writer:
        if results_df.empty:
            pd.DataFrame([{"status": "no_results"}]).to_excel(writer, sheet_name="summary", index=False)
        else:
            results_df.to_excel(writer, sheet_name="summary", index=False)
            for method, sheet_df in sheet_map.items():
                if not sheet_df.empty:
                    sheet_df.to_excel(writer, sheet_name=method[:31], index=False)
    pd.DataFrame(hausman_rows).to_csv(TABLES / "hausman_test_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(lag_rows).to_csv(TABLES / "lagged_panel_results.csv", index=False, encoding="utf-8-sig")
    robust_rows = summarize_robustness(results_df)
    pd.DataFrame(robust_rows).to_csv(TABLES / "panel_robustness_summary.csv", index=False, encoding="utf-8-sig")
    latex_lines = build_latex(results_df)
    (TABLES / "panel_regression_latex.txt").write_text("\n".join(latex_lines), encoding="utf-8")
    logger.info("Panel models completed")


def build_formulas(outcome: str) -> dict[str, str]:
    base_rhs = " + ".join(DIM_COLS + ["ln_gdp", "covid", "bri"])
    return {
        "pooled_ols": f"{outcome} ~ {base_rhs}",
        "region_fe": f"{outcome} ~ {base_rhs} + C(region)",
        "year_fe": f"{outcome} ~ {base_rhs} + C(year)",
        "twoway_fe": f"{outcome} ~ {base_rhs} + C(region) + C(year)",
        "random_effect_proxy": f"{outcome} ~ {base_rhs}",
    }


def build_lag_formula(outcome: str, lag: int) -> str:
    rhs = " + ".join([f"{d}_lag{lag}" for d in DIM_COLS] + ["ln_gdp", "covid", "bri", "C(region)", "C(year)"])
    return f"{outcome} ~ {rhs}"


def build_sample_specs(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "full": df.copy(),
        "exclude_urumqi": df[df["region"] != "乌鲁木齐市"].copy(),
        "exclude_covid_years": df[df["year"] < 2020].copy(),
        "period_2004_2012": df[df["year"].between(2004, 2012)].copy(),
        "period_2013_2019": df[df["year"].between(2013, 2019)].copy(),
        "period_2020_2023": df[df["year"].between(2020, 2023)].copy(),
        "border_only": df[df["border_group"] == "border"].copy(),
        "inland_only": df[df["border_group"] == "inland"].copy(),
        "north_only": df[df["north_south_group"] == "north"].copy(),
        "south_only": df[df["north_south_group"] == "south"].copy(),
    }


def fit_model(df: pd.DataFrame, formula: str, model_name: str) -> dict | None:
    need_cols = [c for c in DIM_COLS if c in formula]
    cols = need_cols + ["ln_gdp", "covid", "bri", "region", "year"]
    y_col = formula.split("~")[0].strip()
    cols.append(y_col)
    cols += [c for c in df.columns if c.startswith("gateway_lag") or c.startswith("transport_lag") or c.startswith("commerce_lag") or c.startswith("processing_lag") or c.startswith("resource_lag") or c.startswith("policy_lag")]
    data = df[list(dict.fromkeys([c for c in cols if c in df.columns]))].copy()
    data = data.dropna()
    if len(data) < 20 or data["region"].nunique() < 3:
        return None
    try:
        if model_name == "random_effect_proxy":
            fit = smf.mixedlm(formula, data=data, groups=data["region"]).fit(reml=False, disp=False)
        else:
            fit = smf.ols(formula, data=data).fit(cov_type="cluster", cov_kwds={"groups": data["region"]})
    except Exception:
        return None
    out = {"nobs": int(fit.nobs), "r2": float(getattr(fit, "rsquared", np.nan))}
    for dim in DIM_COLS:
        coef = fit.params.get(dim, np.nan)
        pval = fit.pvalues.get(dim, np.nan)
        out[f"{dim}_coef"] = coef
        out[f"{dim}_pvalue"] = pval
    return out


def run_hausman_proxy(df: pd.DataFrame, outcome: str, method: str, sample_name: str) -> dict:
    fe = fit_model(df, build_formulas(outcome)["twoway_fe"], "twoway_fe")
    re = fit_model(df, build_formulas(outcome)["random_effect_proxy"], "random_effect_proxy")
    row = {"score_method": method, "outcome": outcome, "sample": sample_name}
    if fe is None or re is None:
        row.update({"hausman_proxy_stat": np.nan, "conclusion": "insufficient"})
        return row
    diffs = []
    for dim in DIM_COLS:
        a = fe.get(f"{dim}_coef", np.nan)
        b = re.get(f"{dim}_coef", np.nan)
        if pd.notna(a) and pd.notna(b):
            diffs.append((a - b) ** 2)
    stat = float(np.nansum(diffs))
    row.update({"hausman_proxy_stat": stat, "conclusion": "prefer_fe" if stat > 0.05 else "prefer_re"})
    return row


def summarize_robustness(df: pd.DataFrame) -> list[dict]:
    rows = []
    core = df[(df["sample"] == "full") & (df["model"] == "twoway_fe")]
    for (method, outcome), grp in core.groupby(["score_method", "outcome"]):
        for dim in DIM_COLS:
            val = grp[f"{dim}_coef"].mean()
            sign = np.sign(val) if pd.notna(val) else np.nan
            compare = df[(df["score_method"] == method) & (df["outcome"] == outcome)]
            stable = compare[f"{dim}_coef"].apply(lambda x: np.sign(x) == sign if pd.notna(x) and pd.notna(sign) else False).mean()
            rows.append({"score_method": method, "outcome": outcome, "dimension": dim, "baseline_coef": val, "sign_stability_ratio": stable})
    return rows


def build_latex(df: pd.DataFrame) -> list[str]:
    lines = ["% Panel regression summary"]
    top = df[(df["sample"] == "full") & (df["model"] == "twoway_fe")].copy()
    for row in top.itertuples():
        lines.append(f"{row.score_method} & {row.outcome} & {row.gateway_coef:.4f} & {row.transport_coef:.4f} & {row.commerce_coef:.4f} & {row.processing_coef:.4f} & {row.resource_coef:.4f} & {row.policy_coef:.4f} \\\\")
    return lines


if __name__ == "__main__":
    main()
