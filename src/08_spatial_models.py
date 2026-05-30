from __future__ import annotations

import numpy as np
import pandas as pd

from common import TABLES, get_logger, load_ability_scores, load_adjacency_matrix, load_trade_panel


def main():
    logger = get_logger("spatial_models.log")
    trade = load_trade_panel()
    ability = load_ability_scores("entropy_global")
    df = trade.merge(ability, on=["region", "year"], how="left")
    w = row_standardize(load_adjacency_matrix())

    moran_rows = []
    lisa_rows = []
    for var in ["trade_total", "export", "import", "composite_score"]:
        for year, sub in df.groupby("year"):
            vec = sub.set_index("region").reindex(w.index)[var].astype(float)
            if vec.isna().any():
                continue
            mi = moran_i(vec.to_numpy(), w.to_numpy())
            moran_rows.append({"year": year, "variable": var, "moran_i": mi, "weight_type": "adjacency"})
            lisa = local_moran(vec.to_numpy(), w.to_numpy())
            for region, val, quadrant in zip(w.index, lisa["local_i"], lisa["quadrant"]):
                lisa_rows.append({"year": year, "variable": var, "region": region, "local_moran_i": val, "quadrant": quadrant})

    pd.DataFrame(moran_rows).to_csv(TABLES / "moran_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(lisa_rows).to_csv(TABLES / "lisa_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(
        [
            {"status": "not_run", "reason": "libpysal/esda/spreg not installed, SLM/SEM/SDM unavailable in this environment"},
        ]
    ).to_excel(TABLES / "spatial_model_results.xlsx", index=False)
    pd.DataFrame(
        [
            {"status": "not_run", "reason": "Direct/indirect effects require spatial regression package support"},
        ]
    ).to_csv(TABLES / "spatial_effects_direct_indirect_total.csv", index=False, encoding="utf-8-sig")
    logger.warning("SLM/SEM/SDM not run: missing libpysal/esda/spreg packages")
    logger.info("Spatial descriptive analysis completed")


def row_standardize(w: pd.DataFrame) -> pd.DataFrame:
    rs = w.sum(axis=1).replace(0, np.nan)
    return w.div(rs, axis=0).fillna(0.0)


def moran_i(x: np.ndarray, w: np.ndarray) -> float:
    z = x - x.mean()
    n = len(x)
    s0 = w.sum()
    num = z @ w @ z
    den = (z**2).sum()
    return float((n / s0) * (num / den)) if den != 0 and s0 != 0 else np.nan


def local_moran(x: np.ndarray, w: np.ndarray) -> dict[str, list]:
    z = (x - x.mean()) / (x.std(ddof=0) if x.std(ddof=0) != 0 else 1)
    wz = w @ z
    local_i = z * wz
    quadrant = []
    for zi, wzi in zip(z, wz):
        if zi >= 0 and wzi >= 0:
            quadrant.append("HH")
        elif zi < 0 and wzi >= 0:
            quadrant.append("LH")
        elif zi < 0 and wzi < 0:
            quadrant.append("LL")
        else:
            quadrant.append("HL")
    return {"local_i": local_i.tolist(), "quadrant": quadrant}


if __name__ == "__main__":
    main()
