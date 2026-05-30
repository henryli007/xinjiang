from __future__ import annotations

import itertools

import pandas as pd

from common import (
    DATASET_SPECS,
    DATA_PROCESSED,
    INTERMEDIATE,
    RESOURCE_STAGE_GROUPS,
    TABLES,
    critic_weights,
    cv_weights,
    entropy_weights,
    equal_weights,
    get_logger,
    minmax_oriented,
    pca_weights,
    score_from_weights,
)


METHOD_TO_FILE = {
    "entropy_yearly": "ability_scores_entropy_yearly.csv",
    "entropy_global": "ability_scores_entropy_global.csv",
    "critic": "ability_scores_critic.csv",
    "cv": "ability_scores_cv.csv",
    "equal": "ability_scores_equal.csv",
    "pca": "ability_scores_pca.csv",
}


def main() -> None:
    logger = get_logger("ability_scoring.log")
    panel = pd.read_csv(DATA_PROCESSED / "cleaned_panel_data.csv")
    panel["final_value"] = pd.to_numeric(panel["final_value"], errors="coerce")

    method_results: dict[str, list[pd.DataFrame]] = {k: [] for k in METHOD_TO_FILE}
    weight_rows: list[dict] = []
    resource_method_rows: list[dict] = []

    for dimension_key, spec in DATASET_SPECS.items():
        dim = panel[panel["dimension_key"] == dimension_key].copy()
        wide = dim.pivot_table(index=["region", "year"], columns="feature_name", values="final_value", aggfunc="mean").reset_index()
        feature_cols = [c for c in wide.columns if c not in {"region", "year"}]
        negative = spec.negative_features

        yearly_frames = []
        for year, sub in wide.groupby("year"):
            x = minmax_oriented(sub[feature_cols], negative)
            weights = entropy_weights(x)
            scores = score_from_weights(x, weights)
            tmp = sub[["region", "year"]].copy()
            tmp[dimension_key] = scores
            yearly_frames.append(tmp)
            for feature, w in weights.items():
                weight_rows.append({"method": "entropy_yearly", "dimension_key": dimension_key, "year": year, "feature": feature, "weight": float(w)})
        method_results["entropy_yearly"].append(pd.concat(yearly_frames, ignore_index=True))

        for method in ["entropy_global", "critic", "cv", "equal", "pca"]:
            x = minmax_oriented(wide[feature_cols], negative)
            weights = build_weights(method, x)
            scores = score_from_weights(x, weights)
            tmp = wide[["region", "year"]].copy()
            tmp[dimension_key] = scores
            method_results[method].append(tmp)
            for feature, w in weights.items():
                weight_rows.append({"method": method, "dimension_key": dimension_key, "year": "global", "feature": feature, "weight": float(w)})

        if dimension_key == "resource":
            resource_method_rows.extend(build_resource_extra_methods(wide, negative, weight_rows))

        logger.info("Scored %s", spec.label)

    for method, frames in method_results.items():
        merged = merge_dimension_scores(frames)
        merged["composite_score"] = merged[[k for k in DATASET_SPECS.keys()]].mean(axis=1)
        merged.to_csv(TABLES / METHOD_TO_FILE[method], index=False, encoding="utf-8-sig")

    pd.DataFrame(resource_method_rows).to_csv(TABLES / "resource_scores_all_methods.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(weight_rows).to_csv(TABLES / "weights_by_method.csv", index=False, encoding="utf-8-sig")
    logger.info("Ability scoring completed")


def build_weights(method: str, x: pd.DataFrame) -> pd.Series:
    if method == "entropy_global":
        return entropy_weights(x)
    if method == "critic":
        return critic_weights(x)
    if method == "cv":
        return cv_weights(x)
    if method == "equal":
        return equal_weights(list(x.columns))
    if method == "pca":
        return pca_weights(x)
    raise ValueError(method)


def merge_dimension_scores(frames: list[pd.DataFrame]) -> pd.DataFrame:
    merged = frames[0]
    for frame in frames[1:]:
        merged = merged.merge(frame, on=["region", "year"], how="outer")
    return merged.sort_values(["year", "region"]).reset_index(drop=True)


def build_resource_extra_methods(wide: pd.DataFrame, negative: set[str], weight_rows: list[dict]) -> list[dict]:
    out_rows: list[dict] = []
    feature_cols = [c for c in wide.columns if c not in {"region", "year"}]
    x = minmax_oriented(wide[feature_cols], negative)
    stage_scores: dict[str, pd.Series] = {}
    for stage_key, stage_features in RESOURCE_STAGE_GROUPS.items():
        cols = [c for c in stage_features if c in x.columns]
        if not cols:
            continue
        w = critic_weights(x[cols])
        for feature, val in w.items():
            weight_rows.append({"method": f"resource_stage1_critic_{stage_key}", "dimension_key": "resource", "year": "global", "feature": feature, "weight": float(val)})
        stage_scores[stage_key] = score_from_weights(x[cols], w)
    if stage_scores:
        stage_df = pd.DataFrame(stage_scores)
        w2 = critic_weights(stage_df)
        stage2_score = score_from_weights(stage_df, w2)
        for idx, row in wide[["region", "year"]].iterrows():
            out_rows.append({"region": row["region"], "year": row["year"], "method": "two_stage_critic", "resource_score": float(stage2_score.iloc[idx])})
        for feature, val in w2.items():
            weight_rows.append({"method": "resource_two_stage_critic", "dimension_key": "resource", "year": "global", "feature": feature, "weight": float(val)})
    single = score_from_weights(x, critic_weights(x))
    pca_score = score_from_weights(x, pca_weights(x))
    equal_score = score_from_weights(x, equal_weights(feature_cols))
    for idx, row in wide[["region", "year"]].iterrows():
        out_rows.extend(
            [
                {"region": row["region"], "year": row["year"], "method": "single_stage_critic", "resource_score": float(single.iloc[idx])},
                {"region": row["region"], "year": row["year"], "method": "pca_resource", "resource_score": float(pca_score.iloc[idx])},
                {"region": row["region"], "year": row["year"], "method": "equal_resource", "resource_score": float(equal_score.iloc[idx])},
            ]
        )
    return out_rows


if __name__ == "__main__":
    main()

