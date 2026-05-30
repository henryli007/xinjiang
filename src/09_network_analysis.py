from __future__ import annotations

import itertools

import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import louvain_communities

from common import TABLES, get_logger, load_adjacency_matrix


def main():
    logger = get_logger("network_analysis.log")
    contrib = pd.read_csv(TABLES / "contribution_total.csv")
    adj = load_adjacency_matrix()
    synergy_rows = []
    comp_orig_rows = []
    comp_improved_rows = []
    metric_rows = []
    node_role_rows = []
    node_role_comp_rows = []
    thresh_rows = []

    for (method, outcome, year), sub in contrib.groupby(["score_method", "outcome", "year"]):
        mat = sub.pivot_table(index="region", columns="dimension", values="contribution", aggfunc="mean").fillna(0.0)
        regions = mat.index.tolist()
        synergy = cosine_matrix(mat.to_numpy())
        comp_orig = 1 - synergy
        comp_improved = improved_complement(mat.to_numpy(), regions, adj)
        synergy_rows.extend(edges_from_matrix(synergy, regions, method, outcome, year))
        comp_orig_rows.extend(edges_from_matrix(comp_orig, regions, method, outcome, year))
        comp_improved_rows.extend(edges_from_matrix(comp_improved, regions, method, outcome, year))

        for name, matrix in [("synergy", synergy), ("complement_original", comp_orig), ("complement_improved", comp_improved)]:
            G = build_graph(matrix, regions, top_pct=None)
            metric_rows.extend(network_metrics(G, method, outcome, year, name))
            roles = node_roles(G, method, outcome, year, name)
            if name == "synergy":
                node_role_rows.extend(roles)
            elif name == "complement_improved":
                node_role_comp_rows.extend(roles)
            for pct in [0.1, 0.2, 0.3]:
                Gt = build_graph(matrix, regions, top_pct=pct)
                thresh_rows.append(threshold_metrics(Gt, method, outcome, year, name, pct))
        logger.info("Built yearly networks for %s %s %s", method, outcome, year)

    pd.DataFrame(synergy_rows).to_csv(TABLES / "synergy_network_edges_by_year.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(comp_orig_rows).to_csv(TABLES / "complement_network_edges_by_year_original.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(comp_improved_rows).to_csv(TABLES / "complement_network_edges_by_year_improved.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metric_rows).to_csv(TABLES / "network_metrics_by_year.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(node_role_rows).to_csv(TABLES / "node_roles_synergy.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(node_role_comp_rows).to_csv(TABLES / "node_roles_complement.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(thresh_rows).to_csv(TABLES / "network_threshold_robustness.csv", index=False, encoding="utf-8-sig")
    logger.warning("Leiden community not run: environment package unavailable")
    logger.info("Network analysis completed")


def cosine_matrix(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    denom = norms @ norms.T
    sim = np.divide(x @ x.T, denom, out=np.zeros_like(denom), where=denom != 0)
    np.fill_diagonal(sim, 0.0)
    return sim


def improved_complement(x: np.ndarray, regions: list[str], adj: pd.DataFrame) -> np.ndarray:
    n = x.shape[0]
    out = np.zeros((n, n))
    sub_adj = adj.reindex(index=regions, columns=regions).fillna(0.0).to_numpy()
    for i, j in itertools.combinations(range(n), 2):
        val = np.sum(np.abs(x[i] - x[j]) * np.maximum(x[i], x[j]))
        geo = np.exp(-1.0 * (1 - sub_adj[i, j]))
        out[i, j] = out[j, i] = val * (1 + geo)
    return out


def edges_from_matrix(mat: np.ndarray, regions: list[str], method: str, outcome: str, year: int) -> list[dict]:
    rows = []
    for i, j in itertools.combinations(range(len(regions)), 2):
        rows.append({"score_method": method, "outcome": outcome, "year": year, "source": regions[i], "target": regions[j], "weight": float(mat[i, j])})
    return rows


def build_graph(mat: np.ndarray, regions: list[str], top_pct: float | None) -> nx.Graph:
    edges = []
    weights = [mat[i, j] for i, j in itertools.combinations(range(len(regions)), 2)]
    threshold = -np.inf
    if top_pct is not None and weights:
        threshold = np.quantile(weights, 1 - top_pct)
    for i, j in itertools.combinations(range(len(regions)), 2):
        w = float(mat[i, j])
        if w > 0 and w >= threshold:
            edges.append((regions[i], regions[j], w))
    G = nx.Graph()
    G.add_nodes_from(regions)
    G.add_weighted_edges_from(edges)
    return G


def network_metrics(G: nx.Graph, method: str, outcome: str, year: int, network_type: str) -> list[dict]:
    if G.number_of_edges() == 0:
        return [{"score_method": method, "outcome": outcome, "year": year, "network_type": network_type, "metric": "empty", "value": 0}]
    rows = []
    density = nx.density(G)
    clustering = nx.average_clustering(G, weight="weight")
    if nx.is_connected(G):
        avg_path = nx.average_shortest_path_length(G)
    else:
        avg_path = np.nan
    efficiency = nx.global_efficiency(G)
    communities = louvain_communities(G, weight="weight", seed=0)
    core_nodes = set(sorted(G.degree(weight="weight"), key=lambda x: x[1], reverse=True)[: max(1, len(G) // 3)])
    rows.extend(
        [
            {"score_method": method, "outcome": outcome, "year": year, "network_type": network_type, "metric": "density", "value": density},
            {"score_method": method, "outcome": outcome, "year": year, "network_type": network_type, "metric": "avg_clustering", "value": clustering},
            {"score_method": method, "outcome": outcome, "year": year, "network_type": network_type, "metric": "avg_path_length", "value": avg_path},
            {"score_method": method, "outcome": outcome, "year": year, "network_type": network_type, "metric": "global_efficiency", "value": efficiency},
            {"score_method": method, "outcome": outcome, "year": year, "network_type": network_type, "metric": "louvain_community_count", "value": len(communities)},
            {"score_method": method, "outcome": outcome, "year": year, "network_type": network_type, "metric": "core_node_count", "value": len(core_nodes)},
        ]
    )
    return rows


def node_roles(G: nx.Graph, method: str, outcome: str, year: int, network_type: str) -> list[dict]:
    deg = dict(G.degree(weight="weight"))
    bet = nx.betweenness_centrality(G, weight="weight")
    close = nx.closeness_centrality(G)
    communities = louvain_communities(G, weight="weight", seed=0) if G.number_of_edges() else [{n} for n in G.nodes]
    community_map = {}
    for idx, com in enumerate(communities, start=1):
        for n in com:
            community_map[n] = idx
    if deg:
        cutoff = np.quantile(list(deg.values()), 0.75)
    else:
        cutoff = 0
    rows = []
    for node in G.nodes:
        rows.append(
            {
                "score_method": method,
                "outcome": outcome,
                "year": year,
                "network_type": network_type,
                "region": node,
                "weighted_degree": deg.get(node, 0.0),
                "betweenness": bet.get(node, 0.0),
                "closeness": close.get(node, 0.0),
                "community_louvain": community_map.get(node),
                "community_leiden": np.nan,
                "core_periphery_role": "core" if deg.get(node, 0.0) >= cutoff else "periphery",
            }
        )
    return rows


def threshold_metrics(G: nx.Graph, method: str, outcome: str, year: int, network_type: str, pct: float) -> dict:
    return {
        "score_method": method,
        "outcome": outcome,
        "year": year,
        "network_type": network_type,
        "threshold_label": f"Top {int(pct * 100)}%",
        "edge_count": G.number_of_edges(),
        "density": nx.density(G),
        "global_efficiency": nx.global_efficiency(G),
    }


if __name__ == "__main__":
    main()
