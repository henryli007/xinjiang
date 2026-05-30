from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import DIMENSION_COLORS, DIMENSION_LABELS, FIGURES_DIR, conclusion_title, despine, save_figure, setup_style, write_figure_md


def main():
    setup_style()
    df = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "contribution_total.csv")
    df = df[(df["score_method"] == "entropy_global") & (df["outcome"] == "trade_total")]
    avg = df.groupby(["region", "dimension"], as_index=False)["contribution"].mean().sort_values("contribution", ascending=False).head(10)
    avg["label"] = avg["region"] + "—" + avg["dimension"].map(DIMENSION_LABELS)

    fig, ax = plt.subplots(figsize=(8.8, 5.3))
    colors = [DIMENSION_COLORS[d] for d in avg["dimension"]]
    ax.barh(avg["label"][::-1], avg["contribution"][::-1], color=colors[::-1], alpha=0.9)
    for i, v in enumerate(avg["contribution"][::-1]):
        ax.text(v + avg["contribution"].max() * 0.01, i, f"{v:.2f}", va="center", fontsize=9)
    conclusion_title(ax, "十个最稳定开放贡献来源集中于门户、资源与加工维度", "地区—维度组合的长期平均贡献 Top10")
    ax.set_xlabel("长期平均贡献值")
    ax.set_ylabel("")
    despine(ax)
    path = FIGURES_DIR / "02_contribution" / "contribution_top10"
    save_figure(fig, path)
    write_figure_md(
        path,
        "贡献Top10横向条形图",
        "展示地区—维度组合中最稳定、最强的开放贡献来源。",
        "Top10 贡献来源高度集中，说明新疆开放支撑存在少数强节点与强维度的集聚效应。",
        "该图用于强化正文中的“贡献集中性”结论。",
        "正文",
        "原论文Top来源图",
        "否",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

