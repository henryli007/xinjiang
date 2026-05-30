from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from plot_style import (
    DIMENSION_LABELS,
    DIMENSION_ORDER,
    FIGURES_DIR,
    average_ability,
    conclusion_title,
    despine,
    save_figure,
    setup_style,
    write_figure_md,
)


def main():
    setup_style()
    avg = average_ability("entropy_global")
    avg = avg.sort_values("composite_score", ascending=False).reset_index(drop=True)
    mat = avg.set_index("region")[DIMENSION_ORDER]

    fig, ax = plt.subplots(figsize=(7.6, 6.5))
    cmap = sns.light_palette("#2878B5", as_cmap=True)
    sns.heatmap(
        mat,
        cmap=cmap,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "长期平均能力得分"},
        annot=False,
        ax=ax,
    )
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat.iloc[i, j]
            color = "white" if val >= mat.values.mean() else "#333333"
            ax.text(j + 0.5, i + 0.5, f"{val:.2f}", ha="center", va="center", fontsize=9, color=color)
    ax.set_xticklabels([DIMENSION_LABELS[c] for c in DIMENSION_ORDER], rotation=0)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
    conclusion_title(ax, "新疆向西开放能力呈现综合核心与专长节点并存格局", "2004—2023年地区六维长期平均能力热力图")
    ax.set_xlabel("")
    ax.set_ylabel("")
    despine(ax)

    path = FIGURES_DIR / "01_ability" / "ability_heatmap"
    save_figure(fig, path)
    write_figure_md(
        path,
        "地区×维度能力热力图",
        "展示15个地区在六个开放能力维度上的长期平均能力强弱对比。",
        "乌鲁木齐、伊犁等综合核心节点居前，同时部分地区在单一维度上具有明显专长。",
        "该图用于证明新疆开放体系并非单中心结构，而是综合核心与专业节点并存。",
        "正文",
        "原论文能力对比类图",
        "否",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

