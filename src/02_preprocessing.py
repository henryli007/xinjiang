from __future__ import annotations

import pandas as pd

from common import (
    DATASET_SPECS,
    DATA_PROCESSED,
    INTERMEDIATE,
    TABLES,
    build_complete_panel,
    eval_formula,
    get_logger,
    max_missing_streak,
    read_excel_first_sheet,
    read_legacy_csv,
    standardize_region,
    zscore_standardize,
)


def main() -> None:
    logger = get_logger("preprocessing.log")
    panel_rows: list[dict] = []
    log_rows: list[dict] = []

    for key, spec in DATASET_SPECS.items():
        df = read_excel_first_sheet(spec_path_from_name(spec.file_name), spec.sheet_name)
        legacy = read_legacy_csv(legacy_path_from_name(spec.legacy_file))
        if "地区名称" not in df.columns or "年份" not in df.columns:
            raise ValueError(f"{spec.label} 缺少地区名称/年份")
        df["地区名称"] = df["地区名称"].map(standardize_region)
        df["年份"] = pd.to_numeric(df["年份"], errors="coerce").astype("Int64")

        feature_candidates = spec.raw_features or [c for c in df.columns if c not in {"地区名称", "年份"}]
        feature_candidates = [c for c in feature_candidates if c in df.columns]
        for col in feature_candidates:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        base = build_complete_panel().merge(df[["地区名称", "年份"] + feature_candidates], on=["地区名称", "年份"], how="left")

        dropped_by_streak: list[str] = []
        if spec.drop_if_missing_streak_ge:
            for feature in feature_candidates:
                streak = base.groupby("地区名称")[feature].apply(max_missing_streak).max()
                if streak >= spec.drop_if_missing_streak_ge and feature not in spec.structural_zero_features:
                    dropped_by_streak.append(feature)
            feature_candidates = [c for c in feature_candidates if c not in dropped_by_streak]

        final_df = base[["地区名称", "年份"]].copy()
        for feature in feature_candidates:
            s = base[feature].copy()
            raw_s = s.copy()
            if feature in spec.structural_zero_features:
                mask = s.isna()
                s.loc[mask] = 0.0
                for idx in s.index[mask]:
                    log_rows.append(log_record(key, spec.label, base, feature, idx, "structural_zero", 0.0))
            elif feature in spec.constant_features:
                mean_map = base.groupby("地区名称")[feature].transform("mean")
                mask = s.isna() & mean_map.notna()
                s.loc[mask] = mean_map.loc[mask]
                for idx in s.index[mask]:
                    log_rows.append(log_record(key, spec.label, base, feature, idx, "constant_by_city", s.loc[idx]))
            else:
                s = interpolate_by_region_year(base[["地区名称", "年份"]].assign(value=s), key, spec.label, feature, log_rows)

            if legacy is not None and feature in legacy.columns:
                merged = pd.DataFrame({"地区名称": base["地区名称"], "年份": base["年份"], "value": s}).merge(
                    legacy[["地区名称", "年份", feature]].rename(columns={feature: "legacy_value"}),
                    on=["地区名称", "年份"],
                    how="left",
                )
                mask = merged["value"].isna() & merged["legacy_value"].notna()
                if mask.any():
                    s.loc[mask] = merged.loc[mask, "legacy_value"].values
                    for idx in s.index[mask]:
                        log_rows.append(log_record(key, spec.label, base, feature, idx, "substitute_legacy_reference", s.loc[idx]))

            unresolved = s.isna()
            for idx in s.index[unresolved]:
                log_rows.append(log_record(key, spec.label, base, feature, idx, "unresolved", None))

            final_df[feature] = s
            panel_rows.extend(
                build_long_rows(base, raw_s, s, key, spec.label, feature, False, feature in spec.negative_features)
            )

        for new_feature, formula in spec.derived_features.items():
            inputs = [x.strip() for x in formula.replace(" / ", " + ").split(" + ")]
            if any(col not in final_df.columns and col not in base.columns for col in inputs):
                continue
            source_df = final_df.combine_first(base)
            derived = pd.to_numeric(eval_formula(source_df, formula), errors="coerce")
            if new_feature in spec.structural_zero_features:
                derived = derived.fillna(0.0)
            if legacy is not None and new_feature in legacy.columns:
                merged = pd.DataFrame({"地区名称": base["地区名称"], "年份": base["年份"], "value": derived}).merge(
                    legacy[["地区名称", "年份", new_feature]].rename(columns={new_feature: "legacy_value"}),
                    on=["地区名称", "年份"],
                    how="left",
                )
                mask = merged["value"].isna() & merged["legacy_value"].notna()
                derived.loc[mask] = merged.loc[mask, "legacy_value"].values
                for idx in derived.index[mask]:
                    log_rows.append(log_record(key, spec.label, base, new_feature, idx, "substitute_legacy_reference", derived.loc[idx]))
            final_df[new_feature] = derived
            panel_rows.extend(
                build_long_rows(base, pd.Series([pd.NA] * len(base)), derived, key, spec.label, new_feature, True, new_feature in spec.negative_features)
            )

        final_df.to_csv(INTERMEDIATE / f"{key}_processed_wide.csv", index=False, encoding="utf-8-sig")
        logger.info("Preprocessed %s with %s final features", spec.label, final_df.shape[1] - 2)

    panel_df = pd.DataFrame(panel_rows)
    panel_df["standardized_value"] = panel_df.groupby(["dimension_key", "feature_name"])["final_value"].transform(zscore_standardize)
    panel_df.to_csv(DATA_PROCESSED / "cleaned_panel_data.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(log_rows).to_csv(TABLES / "missing_value_log.csv", index=False, encoding="utf-8-sig")
    logger.info("Preprocessing completed")


def spec_path_from_name(file_name: str):
    from common import DATA_RAW

    return DATA_RAW / file_name


def legacy_path_from_name(file_name: str):
    from common import DATA_RAW

    return DATA_RAW / "legacy_reference" / file_name


def interpolate_by_region_year(df: pd.DataFrame, dataset_key: str, dataset_label: str, feature: str, log_rows: list[dict]) -> pd.Series:
    out = pd.Series(index=df.index, dtype=float)
    for region, sub in df.groupby("地区名称", sort=False):
        s = pd.to_numeric(sub["value"], errors="coerce")
        filled = s.interpolate(method="linear", limit_direction="both")
        idxs = sub.index
        mask = s.isna() & filled.notna()
        for local_idx, global_idx in enumerate(idxs):
            out.loc[global_idx] = filled.iloc[local_idx]
            if bool(mask.iloc[local_idx]):
                log_rows.append(
                    {
                        "dataset_key": dataset_key,
                        "dataset_label": dataset_label,
                        "dimension": dataset_label,
                        "region": region,
                        "year": int(df.loc[global_idx, "年份"]),
                        "feature": feature,
                        "reason": "interpolation",
                        "filled_value": float(filled.iloc[local_idx]),
                    }
                )
    return out


def build_long_rows(base: pd.DataFrame, raw_series: pd.Series, final_series: pd.Series, key: str, label: str, feature: str, is_derived: bool, is_negative: bool) -> list[dict]:
    return [
        {
            "region": base.iloc[i]["地区名称"],
            "year": int(base.iloc[i]["年份"]),
            "dimension_key": key,
            "dimension_label": label,
            "feature_name": feature,
            "raw_value": raw_series.iloc[i] if i < len(raw_series) else pd.NA,
            "final_value": final_series.iloc[i],
            "is_derived": int(is_derived),
            "direction": "negative" if is_negative else "positive",
        }
        for i in range(len(base))
    ]


def log_record(key: str, label: str, base: pd.DataFrame, feature: str, idx: int, reason: str, value):
    return {
        "dataset_key": key,
        "dataset_label": label,
        "dimension": label,
        "region": base.loc[idx, "地区名称"],
        "year": int(base.loc[idx, "年份"]),
        "feature": feature,
        "reason": reason,
        "filled_value": value,
    }


if __name__ == "__main__":
    main()

