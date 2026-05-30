from __future__ import annotations

import numpy as np
import pandas as pd

from common import TABLES, get_logger, load_ability_scores, load_adjacency_matrix, load_trade_panel


YEARS_TO_TEST = [2012, 2016, 2020, 2023]


def main():
    logger = get_logger("qap_mrqap.log")
    synergy = pd.read_csv(TABLES / "synergy_network_edges_by_year.csv")
    comp = pd.read_csv(TABLES / "complement_network_edges_by_year_improved.csv")
    trade = load_trade_panel()
    ability = load_ability_scores("entropy_global")
    adj = load_adjacency_matrix()

    qap_rows = []
    mrqap_rows = []
    summary_lines = []

    for net_name, edge_df in [("synergy", synergy), ("complement", comp)]:
        for year in YEARS_TO_TEST + ["long_run_avg"]:
            y_mat, regions = build_dep_matrix(edge_df, year)
            if y_mat is None:
                continue
            Xmats = build_explanatory_matrices(trade, ability, adj, regions, year)
            for name, mat in Xmats.items():
                r, p = qap_corr(y_mat, mat, perms=1000)
                qap_rows.append({"network": net_name, "year": year, "matrix": name, "qap_corr": r, "p_value": p})
            mr = mrqap(y_mat, Xmats, perms=1000)
            for name, vals in mr.items():
                mrqap_rows.append({"network": net_name, "year": year, "variable": name, **vals})
            summary_lines.append(f"{net_name} {year}: tested {len(Xmats)} drivers")

    pd.DataFrame(qap_rows).to_csv(TABLES / "qap_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(mrqap_rows).to_csv(TABLES / "mrqap_results.csv", index=False, encoding="utf-8-sig")
    (TABLES / "qap_mechanism_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")
    logger.info("QAP/MRQAP completed")


def build_dep_matrix(edge_df: pd.DataFrame, year) -> tuple[np.ndarray | None, list[str]]:
    sub = edge_df.copy()
    if year != "long_run_avg":
        sub = sub[sub["year"] == year]
    if sub.empty:
        return None, []
    if year == "long_run_avg":
        sub = sub.groupby(["source", "target"], as_index=False)["weight"].mean()
    regions = sorted(set(sub["source"]) | set(sub["target"]))
    idx = {r: i for i, r in enumerate(regions)}
    mat = np.zeros((len(regions), len(regions)))
    for row in sub.itertuples():
        i, j = idx[row.source], idx[row.target]
        mat[i, j] = mat[j, i] = row.weight
    return mat, regions


def build_explanatory_matrices(trade: pd.DataFrame, ability: pd.DataFrame, adj: pd.DataFrame, regions: list[str], year) -> dict[str, np.ndarray]:
    if year == "long_run_avg":
        t = trade.groupby("region", as_index=False)[["gdp", "secondary_gdp"]].mean()
        a = ability.groupby("region", as_index=False)[["gateway", "transport", "commerce", "processing", "resource", "policy"]].mean()
    else:
        t = trade[trade["year"] == year][["region", "gdp", "secondary_gdp"]].copy()
        a = ability[ability["year"] == year][["region", "gateway", "transport", "commerce", "processing", "resource", "policy"]].copy()
    merged = pd.DataFrame({"region": regions}).merge(t, on="region", how="left").merge(a, on="region", how="left")
    gdp = merged["gdp"].fillna(merged["gdp"].mean()).to_numpy()
    sec = merged["secondary_gdp"].fillna(merged["secondary_gdp"].mean()).to_numpy()
    ability_mat = merged[["gateway", "transport", "commerce", "processing", "resource", "policy"]].fillna(0.0).to_numpy()
    X = {
        "geographic_adjacency": adj.reindex(index=regions, columns=regions).fillna(0.0).to_numpy(),
        "geographic_distance_proxy": shortest_path_proxy(adj.reindex(index=regions, columns=regions).fillna(0.0).to_numpy()),
        "economic_scale_diff": pairwise_abs(gdp),
        "industry_structure_diff": pairwise_abs(np.divide(sec, gdp, out=np.zeros_like(sec, dtype=float), where=gdp != 0)),
        "policy_platform_diff": pairwise_abs(ability_mat[:, -1]),
        "ability_structure_diff": pairwise_l1(ability_mat),
    }
    return X


def shortest_path_proxy(adj: np.ndarray) -> np.ndarray:
    n = adj.shape[0]
    dist = np.where(adj > 0, 1.0, np.inf)
    np.fill_diagonal(dist, 0.0)
    for k in range(n):
        dist = np.minimum(dist, dist[:, [k]] + dist[[k], :])
    finite = dist[np.isfinite(dist)]
    maxf = finite.max() if finite.size else 1.0
    dist[~np.isfinite(dist)] = maxf + 1
    return dist


def pairwise_abs(x: np.ndarray) -> np.ndarray:
    return np.abs(x[:, None] - x[None, :])


def pairwise_l1(x: np.ndarray) -> np.ndarray:
    n = x.shape[0]
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            out[i, j] = out[j, i] = np.abs(x[i] - x[j]).sum()
    return out


def vectorize_upper(mat: np.ndarray) -> np.ndarray:
    iu = np.triu_indices_from(mat, k=1)
    return mat[iu]


def qap_corr(y_mat: np.ndarray, x_mat: np.ndarray, perms: int = 1000) -> tuple[float, float]:
    y = vectorize_upper(y_mat)
    x = vectorize_upper(x_mat)
    obs = np.corrcoef(y, x)[0, 1]
    rng = np.random.default_rng(0)
    null = []
    for _ in range(perms):
        perm = rng.permutation(y_mat.shape[0])
        xp = x_mat[perm][:, perm]
        null.append(np.corrcoef(y, vectorize_upper(xp))[0, 1])
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (len(null) + 1)
    return float(obs), float(p)


def mrqap(y_mat: np.ndarray, Xmats: dict[str, np.ndarray], perms: int = 1000) -> dict[str, dict]:
    y = vectorize_upper(y_mat)
    X = np.column_stack([vectorize_upper(v) for v in Xmats.values()])
    X = np.column_stack([np.ones(len(y)), X])
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    rng = np.random.default_rng(0)
    null = []
    mats = list(Xmats.values())
    for _ in range(perms):
        perm = rng.permutation(y_mat.shape[0])
        yp = vectorize_upper(y_mat[perm][:, perm])
        null.append(np.linalg.lstsq(X, yp, rcond=None)[0][1:])
    null_arr = np.vstack(null)
    out = {}
    for i, name in enumerate(Xmats.keys(), start=1):
        p = (np.sum(np.abs(null_arr[:, i - 1]) >= abs(beta[i])) + 1) / (len(null_arr) + 1)
        out[name] = {"beta": float(beta[i]), "p_value": float(p)}
    return out


if __name__ == "__main__":
    main()
