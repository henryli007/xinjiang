from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
import pandas as pd

from common import TABLES, get_logger


def main():
    logger = get_logger("resilience_simulation.log")
    synergy = pd.read_csv(TABLES / "synergy_network_edges_by_year.csv")
    comp = pd.read_csv(TABLES / "complement_network_edges_by_year_improved.csv")
    contrib = pd.read_csv(TABLES / "contribution_total.csv")

    syn_rows = []
    comp_rows = []
    priority_rows = []

    for net_name, edge_df, store in [("synergy", synergy, syn_rows), ("complement", comp, comp_rows)]:
        latest = edge_df.sort_values("year").groupby(["score_method", "outcome"]).tail(edge_df["year"].nunique())
        for (method, outcome), sub in latest.groupby(["score_method", "outcome"]):
            G = graph_from_edges(sub)
            if G.number_of_edges() == 0:
                continue
            e0 = nx.global_efficiency(G)
            deg = dict(G.degree(weight="weight"))
            bet = nx.betweenness_centrality(G, weight="weight")
            for node in G.nodes:
                H = G.copy()
                H.remove_node(node)
                e1 = nx.global_efficiency(H) if H.number_of_nodes() > 1 else 0.0
                res = (e0 - e1) / e0 if e0 else 0.0
                row = {"network": net_name, "score_method": method, "outcome": outcome, "region": node, "efficiency_original": e0, "efficiency_without_node": e1, "resilience_contribution": res, "weighted_degree": deg.get(node, 0.0), "betweenness": bet.get(node, 0.0)}
                store.append(row)
    syn_df = pd.DataFrame(syn_rows)
    comp_df = pd.DataFrame(comp_rows)
    syn_df.to_csv(TABLES / "node_removal_synergy.csv", index=False, encoding="utf-8-sig")
    comp_df.to_csv(TABLES / "node_removal_complement.csv", index=False, encoding="utf-8-sig")

    base = contrib[(contrib["score_method"] == "entropy_global") & (contrib["outcome"] == "trade_total") & (contrib["year"] == contrib["year"].max())]
    base_score = base.groupby("region", as_index=False)["contribution"].sum().rename(columns={"contribution": "open_contribution_total"})
    merged = syn_df.merge(comp_df[["region", "resilience_contribution"]].rename(columns={"resilience_contribution": "complement_resilience"}), on="region", how="outer")
    merged = merged.merge(base_score, on="region", how="left")
    for col in ["weighted_degree", "betweenness", "resilience_contribution", "complement_resilience", "open_contribution_total"]:
        merged[f"{col}_z"] = z(merged[col])
    merged["node_importance_index"] = merged[[c for c in merged.columns if c.endswith("_z")]].mean(axis=1)
    merged.to_csv(TABLES / "resilience_priority_index.csv", index=False, encoding="utf-8-sig")
    logger.info("Resilience simulation completed")


def graph_from_edges(df: pd.DataFrame) -> nx.Graph:
    G = nx.Graph()
    for row in df.itertuples():
        G.add_edge(row.source, row.target, weight=row.weight)
    return G


def z(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    std = s.std(ddof=0)
    return (s - s.mean()) / std if std not in [0, np.nan] else pd.Series(0.0, index=s.index)


if __name__ == "__main__":
    main()
