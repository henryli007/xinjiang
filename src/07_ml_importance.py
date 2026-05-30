from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold

from common import TABLES, get_logger, load_ability_scores, load_trade_panel


OUTCOMES = ["ln_trade_total", "ln_export", "ln_import"]
FEATURES = ["gateway", "transport", "commerce", "processing", "resource", "policy", "ln_gdp", "covid", "bri"]


def main():
    logger = get_logger("ml_importance.log")
    trade = load_trade_panel()
    ability = load_ability_scores("entropy_global")
    df = trade.merge(ability, on=["region", "year"], how="left")

    models = {
        "RandomForest": RandomForestRegressor(n_estimators=300, random_state=0),
        "Lasso": Lasso(alpha=0.001, max_iter=10000, random_state=0),
        "Ridge": Ridge(alpha=1.0, random_state=0),
        "ElasticNet": ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=10000, random_state=0),
    }
    for optional in ["xgboost", "lightgbm", "shap"]:
        try:
            __import__(optional)
        except Exception:
            logger.warning("%s unavailable", optional)

    perf_rows = []
    imp_rows = []
    shap_rows = []
    compare_rows = []
    cv = GroupKFold(n_splits=5)

    for outcome in OUTCOMES:
        sub = df.dropna(subset=FEATURES + [outcome]).copy()
        y = sub[outcome]
        X = sub[FEATURES]
        groups = sub["region"]
        for model_name, model in models.items():
            fold_preds = []
            fold_true = []
            fold_importances = []
            for train_idx, test_idx in cv.split(X, y, groups):
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                fold_preds.extend(pred.tolist())
                fold_true.extend(y_test.tolist())
                pi = permutation_importance(model, X_test, y_test, n_repeats=8, random_state=0)
                fold_importances.append(pi.importances_mean)
            r2 = r2_score(fold_true, fold_preds)
            rmse = mean_squared_error(fold_true, fold_preds, squared=False)
            mae = mean_absolute_error(fold_true, fold_preds)
            perf_rows.append({"model": model_name, "outcome": outcome, "r2": r2, "rmse": rmse, "mae": mae})
            avg_importance = np.mean(np.vstack(fold_importances), axis=0)
            for feature, val in zip(FEATURES, avg_importance):
                imp_rows.append({"model": model_name, "outcome": outcome, "feature": feature, "permutation_importance": float(val)})
                shap_rows.append({"model": model_name, "outcome": outcome, "feature": feature, "shap_importance": np.nan, "status": "shap_not_available_or_not_run"})

        panel_proxy = linear_coeff_ranking(X, y)
        ml_top = (
            pd.DataFrame([r for r in imp_rows if r["outcome"] == outcome and r["model"] == "RandomForest"])
            .sort_values("permutation_importance", ascending=False)[["feature", "permutation_importance"]]
        )
        for rank, row in enumerate(ml_top.itertuples(), start=1):
            compare_rows.append({"outcome": outcome, "feature": row.feature, "ml_rank_random_forest": rank, "panel_proxy_rank": panel_proxy.get(row.feature), "is_core_ability_feature": int(row.feature in FEATURES[:6])})

    pd.DataFrame(perf_rows).to_csv(TABLES / "ml_model_performance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(imp_rows).to_csv(TABLES / "permutation_importance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(shap_rows).to_csv(TABLES / "shap_importance.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(compare_rows).to_csv(TABLES / "importance_comparison_table.csv", index=False, encoding="utf-8-sig")
    logger.info("ML importance completed")


def linear_coeff_ranking(X: pd.DataFrame, y: pd.Series) -> dict[str, int]:
    model = Ridge(alpha=1.0, random_state=0)
    model.fit(X, y)
    coef = pd.Series(np.abs(model.coef_), index=X.columns).sort_values(ascending=False)
    return {feat: idx + 1 for idx, feat in enumerate(coef.index)}


if __name__ == "__main__":
    main()
