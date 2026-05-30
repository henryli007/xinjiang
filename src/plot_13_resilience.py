from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import FIGURES_DIR, conclusion_title, despine, save_figure, setup_style, write_figure_md


def main():
    setup_style()
    syn = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "node_removal_synergy.csv")
    comp = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "node_removal_complement.csv")
    syn = syn[(syn["score_method"] == "entropy_global") & (syn["outcome"] == "trade_total")].drop_duplicates(subset=["region"]).sort_values("resilience_contribution", ascending=False)
    comp = comp[(comp["score_method"] == "entropy_global") & (comp["outcome"] == "trade_total")].drop_duplicates(subset=["region"]).sort_values("resilience_contribution", ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 6.0), sharex=False)
    for ax, df, ttl in zip(axes, [syn, comp], ["协同网络", "互补网络"]):
        ax.barh(df["region"][::-1], df["resilience_contribution"][::-1], color="#2878B5" if ttl == "协同网络" else "#E67E22", alpha=0.9)
        ax.set_title(ttl, fontsize=11, loc="left")
        ax.set_xlabel("删除节点后的效率下降比例")
        despine(ax)
    fig.suptitle("节点删除实验量化了核心节点对系统韧性的边际贡献", x=0.05, ha="left", fontsize=14, fontweight="bold")
    path = FIGURES_DIR / "07_policy" / "resilience_node_removal"
    save_figure(fig, path)
    write_figure_md(
        path,
        "节点删除实验图",
        "比较移除不同节点后协同网络和互补网络效率的下降幅度。",
        "并非所有中心节点都具有同等韧性价值，部分节点对系统稳定性更关键。",
        "该图用于把网络中心性进一步转化为系统韧性解释。",
        "正文",
        "原论文节点删除实验图",
        "否",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

