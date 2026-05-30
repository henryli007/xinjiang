from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import DIMENSION_COLORS, DIMENSION_ORDER, DIMENSION_SHORT, FIGURES_DIR, conclusion_title, save_figure, setup_style, write_figure_md


def main():
    setup_style()
    df = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "contribution_total.csv")
    df = df[(df["score_method"] == "entropy_global") & (df["outcome"] == "trade_total")]
    avg = df.groupby(["region", "dimension"], as_index=False)[["relative_competitiveness", "normalized_driving_strength"]].mean()
    regions = sorted(avg["region"].unique())
    xcut = avg["relative_competitiveness"].median()
    ycut = avg["normalized_driving_strength"].median()

    fig, axes = plt.subplots(3, 5, figsize=(14, 9), sharex=True, sharey=True)
    for ax, region in zip(axes.flat, regions):
        sub = avg[avg["region"] == region]
        ax.axvspan(0, xcut, ymin=0, ymax=ycut, color="#F7F7F7", alpha=0.6)
        ax.axvspan(xcut, 1, ymin=0, ymax=ycut, color="#FBF8F2", alpha=0.6)
        ax.axvspan(0, xcut, ymin=ycut, ymax=1, color="#F4F8FB", alpha=0.6)
        ax.axvspan(xcut, 1, ymin=ycut, ymax=1, color="#FAF3F1", alpha=0.6)
        ax.axvline(xcut, color="#999999", linestyle="--", linewidth=0.8)
        ax.axhline(ycut, color="#999999", linestyle="--", linewidth=0.8)
        for row in sub.itertuples():
            ax.scatter(row.relative_competitiveness, row.normalized_driving_strength, color=DIMENSION_COLORS[row.dimension], s=55)
            ax.text(row.relative_competitiveness + 0.015, row.normalized_driving_strength + 0.015, DIMENSION_SHORT[row.dimension], fontsize=9)
        ax.text(0.02, 0.96, "生存支柱", transform=ax.transAxes, fontsize=8, color="#AAAAAA", va="top")
        ax.text(0.68, 0.96, "王牌维度", transform=ax.transAxes, fontsize=8, color="#AAAAAA", va="top")
        ax.text(0.02, 0.05, "边缘维度", transform=ax.transAxes, fontsize=8, color="#AAAAAA")
        ax.text(0.68, 0.05, "优势闲置", transform=ax.transAxes, fontsize=8, color="#AAAAAA")
        ax.set_title(region, fontsize=10)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    fig.suptitle("15个节点的开放支撑结构呈现王牌、闲置与生存支柱分化", x=0.05, ha="left", fontsize=14, fontweight="bold")
    path = FIGURES_DIR / "03_quadrant" / "quadrant_small_multiples"
    save_figure(fig, path)
    write_figure_md(
        path,
        "四象限小多图",
        "展示每个地区六个维度的相对竞争力与内部支撑权重组合位置。",
        "15个节点在四象限中的分布差异明显，说明开放支撑结构存在高度异质性。",
        "该图用于从节点内部结构角度解释地区差异，而不是只比较总分高低。",
        "正文",
        "原论文四象限图",
        "否",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

