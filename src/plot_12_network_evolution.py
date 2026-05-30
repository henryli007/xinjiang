from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import FIGURES_DIR, conclusion_title, despine, save_figure, setup_style, write_figure_md


def main():
    setup_style()
    df = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "network_metrics_by_year.csv")
    df = df[(df["score_method"] == "entropy_global") & (df["outcome"] == "trade_total") & (df["network_type"] == "synergy")]
    metrics = {
        "density": "网络密度",
        "avg_clustering": "平均聚类系数",
        "global_efficiency": "全局效率",
        "louvain_community_count": "社区数量",
    }
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), sharex=True)
    for ax, (metric, label) in zip(axes.flat, metrics.items()):
        sub = df[df["metric"] == metric]
        ax.plot(sub["year"], sub["value"], color="#34495E", linewidth=1.8)
        for year in [2013, 2020, 2023]:
            ax.axvline(year, color="#999999", linestyle="--", linewidth=0.8)
        ax.set_title(label, fontsize=11, loc="left")
        ax.set_xlabel("年份")
        ax.set_ylabel("")
        despine(ax)
    fig.suptitle("新疆开放系统网络联系强度在关键政策与冲击阶段出现结构变化", x=0.05, ha="left", fontsize=14, fontweight="bold")
    path = FIGURES_DIR / "06_network" / "network_evolution_metrics"
    save_figure(fig, path)
    write_figure_md(
        path,
        "网络指标时序图",
        "展示协同网络关键结构指标在2004—2023年间的变化轨迹。",
        "政策节点和冲击年份附近的指标变化表明网络结构并非平稳演化。",
        "该图用于解释开放系统网络演化背后的阶段性变化。",
        "正文",
        "原论文网络时序图",
        "否",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

