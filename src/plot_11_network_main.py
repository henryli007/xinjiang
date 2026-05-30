from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from plot_style import DIMENSION_COLORS, FIGURES_DIR, PROJECT_ROOT, average_ability, export_positions_json, region_positions_from_geojson, save_figure, setup_style, write_figure_md


def main():
    setup_style()
    contribution = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "contribution_total.csv")
    contrib_avg = contribution[(contribution["score_method"] == "entropy_global") & (contribution["outcome"] == "trade_total")].groupby(["region", "dimension"], as_index=False)["contribution"].mean()
    total_score = contrib_avg.groupby("region", as_index=False)["contribution"].sum().rename(columns={"contribution": "total_contribution"})
    main_dim = contrib_avg.loc[contrib_avg.groupby("region")["contribution"].idxmax()][["region", "dimension"]]
    node_meta = total_score.merge(main_dim, on="region", how="left")
    node_meta["size"] = 300 + 1400 * (node_meta["total_contribution"] / node_meta["total_contribution"].max())

    pos = region_positions_from_geojson()
    pos_path = FIGURES_DIR / "06_network" / "positions.json"
    export_positions_json(pos, pos_path)

    draw_network(
        FIGURES_DIR.parents[0] / "tables" / "synergy_network_edges_by_year.csv",
        "synergy_network",
        "协同网络显示现实开放支撑已形成跨区域组织结构",
        node_meta,
        pos,
        "正文",
    )
    draw_network(
        FIGURES_DIR.parents[0] / "tables" / "complement_network_edges_by_year_improved.csv",
        "complement_network",
        "互补网络揭示南北疆、边境与腹地之间的潜在补位空间",
        node_meta,
        pos,
        "正文",
    )


def draw_network(csv_path: Path, output_name: str, title: str, node_meta: pd.DataFrame, positions: dict, placement: str):
    edges = pd.read_csv(csv_path)
    avg = edges.groupby(["source", "target"], as_index=False)["weight"].mean()
    threshold = avg["weight"].quantile(0.8)
    avg = avg[avg["weight"] >= threshold].copy()
    G = nx.Graph()
    for row in avg.itertuples():
        G.add_edge(row.source, row.target, weight=row.weight)
    for row in node_meta.itertuples():
        G.add_node(row.region, size=row.size, color=DIMENSION_COLORS.get(row.dimension, "#34495E"))

    fig, ax = plt.subplots(figsize=(10, 8))
    pos = {n: positions.get(n, (0, 0)) for n in G.nodes}
    widths = [1.0 + 4.0 * (d["weight"] / avg["weight"].max()) for _, _, d in G.edges(data=True)]
    alphas = [0.25 + 0.6 * (d["weight"] / avg["weight"].max()) for _, _, d in G.edges(data=True)]
    for (u, v, d), w, a in zip(G.edges(data=True), widths, alphas):
        nx.draw_networkx_edges(G, pos, edgelist=[(u, v)], width=w, alpha=a, edge_color="#9E9E9E", ax=ax)
    nx.draw_networkx_nodes(
        G,
        pos,
        node_size=[G.nodes[n]["size"] for n in G.nodes],
        node_color=[G.nodes[n]["color"] for n in G.nodes],
        edgecolors="white",
        linewidths=1.0,
        ax=ax,
    )
    deg = dict(G.degree(weight="weight"))
    bet = nx.betweenness_centrality(G, weight="weight")
    labels = set(sorted(deg, key=deg.get, reverse=True)[:5]) | set(sorted(bet, key=bet.get, reverse=True)[:5])
    for n in labels:
        x, y = pos[n]
        ax.text(x + 0.015, y + 0.01, n.replace("市", "").replace("地区", ""), fontsize=9, ha="left", va="center")
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold")
    ax.set_axis_off()
    path = FIGURES_DIR / "06_network" / output_name
    save_figure(fig, path)
    write_figure_md(
        path,
        "网络主图",
        "展示长期平均强联系下的主网络结构、核心节点与关键边。",
        "强边并不平均分布，核心与桥梁节点构成了网络组织的主要骨架。",
        "该图用于说明开放系统已经形成网络化结构，而不是孤立节点集合。",
        placement,
        f"原论文{output_name}",
        "是",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
