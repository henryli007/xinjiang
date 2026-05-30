from __future__ import annotations

import numpy as np
import pandas as pd

from common import (
    CANONICAL_REGIONS,
    DATASET_SPECS,
    TABLES,
    YEARS,
    classify_outliers,
    get_logger,
    read_excel_first_sheet,
    standardize_region,
    suspicious_unit_mask,
)


def main() -> None:
    logger = get_logger("data_audit.log")
    dataset_rows: list[dict] = []
    missing_rows: list[dict] = []
    outlier_rows: list[dict] = []

    for key, spec in DATASET_SPECS.items():
        path = spec.file_name
        df = read_excel_first_sheet(spec_path := spec_path_from_name(path), spec.sheet_name)
        if "地区名称" not in df.columns or "年份" not in df.columns:
            raise ValueError(f"{spec.label} 缺少地区名称/年份列")
        df["地区名称"] = df["地区名称"].map(standardize_region)
        df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
        feature_cols = [c for c in df.columns if c not in {"地区名称", "年份"}]
        for col in feature_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        region_count = int(df["地区名称"].dropna().nunique())
        year_count = int(df["年份"].dropna().nunique())
        expected = len(CANONICAL_REGIONS) * len(YEARS)
        observed = int(df.dropna(subset=["地区名称", "年份"]).shape[0])
        dataset_rows.append(
            {
                "dataset_key": key,
                "dataset_label": spec.label,
                "rows": observed,
                "expected_rows": expected,
                "region_count": region_count,
                "expected_region_count": len(CANONICAL_REGIONS),
                "year_count": year_count,
                "expected_year_count": len(YEARS),
                "is_complete_panel": observed == expected and region_count == len(CANONICAL_REGIONS) and year_count == len(YEARS),
            }
        )

        for feature in feature_cols:
            series = df[feature]
            desc = series.describe(percentiles=[0.25, 0.5, 0.75]).to_dict()
            missing_rows.append(
                {
                    "stat_level": "feature",
                    "dataset_key": key,
                    "dataset_label": spec.label,
                    "feature": feature,
                    "missing_count": int(series.isna().sum()),
                    "missing_rate": float(series.isna().mean()),
                    "non_missing_count": int(series.notna().sum()),
                    "mean": desc.get("mean"),
                    "std": desc.get("std"),
                    "min": desc.get("min"),
                    "p25": desc.get("25%"),
                    "median": desc.get("50%"),
                    "p75": desc.get("75%"),
                    "max": desc.get("max"),
                }
            )
            iqr_mask, z_mask = classify_outliers(series)
            unit_mask = suspicious_unit_mask(df[["地区名称", "年份", feature]].rename(columns={feature: "value"}), "value")
            outlier_rows.append(
                {
                    "dataset_key": key,
                    "dataset_label": spec.label,
                    "feature": feature,
                    "iqr_outlier_count": int(iqr_mask.sum()),
                    "zscore_outlier_count": int(z_mask.sum()),
                    "suspected_unit_inconsistency_count": int(unit_mask.sum()),
                    "structural_zero_count": int(series.fillna(np.nan).eq(0).sum()) if feature in spec.structural_zero_features else 0,
                }
            )

        for region, sub in df.groupby("地区名称"):
            feature_mat = sub[feature_cols]
            missing_rows.append(
                {
                    "stat_level": "region",
                    "dataset_key": key,
                    "dataset_label": spec.label,
                    "region": region,
                    "missing_count": int(feature_mat.isna().sum().sum()),
                    "missing_rate": float(feature_mat.isna().mean().mean()),
                }
            )
        for year, sub in df.groupby("年份"):
            feature_mat = sub[feature_cols]
            missing_rows.append(
                {
                    "stat_level": "year",
                    "dataset_key": key,
                    "dataset_label": spec.label,
                    "year": int(year) if pd.notna(year) else None,
                    "missing_count": int(feature_mat.isna().sum().sum()),
                    "missing_rate": float(feature_mat.isna().mean().mean()),
                }
            )
        logger.info("Audited %s with %s features", spec.label, len(feature_cols))

    pd.DataFrame(dataset_rows).to_csv(TABLES / "data_audit_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(missing_rows).to_csv(TABLES / "missing_value_summary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(outlier_rows).to_csv(TABLES / "outlier_summary.csv", index=False, encoding="utf-8-sig")
    logger.info("Data audit completed")


def spec_path_from_name(file_name: str):
    from common import DATA_RAW

    return DATA_RAW / file_name


if __name__ == "__main__":
    main()
