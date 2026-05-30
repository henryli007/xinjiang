from __future__ import annotations

import matplotlib.pyplot as plt

from plot_style import (
    DIMENSION_COLORS,
    DIMENSION_LABELS,
    DIMENSION_ORDER,
    FIGURES_DIR,
    conclusion_title,
    despine,
    load_ability,
    save_figure,
    setup_style,
    write_figure_md,
)


def main():
    setup_style()
    ability = load_ability("entropy_global")
    yearly = ability.groupby("year", as_index=False)[DIMENSION_ORDER].mean()
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    for dim in DIMENSION_ORDER:
        ax.plot(yearly["year"], yearly[dim], color=DIMENSION_COLORS[dim], linewidth=1.8, label=DIMENSION_LABELS[dim])
    for year in [2013, 2020, 2023]:
        ax.axvline(year, color="#999999", linestyle="--", linewidth=0.9, alpha=0.7)
    conclusion_title(ax, "2004—2023年新疆开放能力由单点支撑转向多维波动演化", "全疆15地区六维平均能力时序")
    ax.set_xlabel("年份")
    ax.set_ylabel("能力得分")
    ax.legend(ncol=3, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    despine(ax)
    path = FIGURES_DIR / "01_ability" / "ability_timeseries"
    save_figure(fig, path)
    write_figure_md(
        path,
        "全疆6维能力时序演化图",
        "展示2004—2023年六个开放能力维度在全疆范围内的平均演化轨迹。",
        "不同维度并非同步上升，2013年后和2020年后存在明显节奏变化。",
        "该图用于解释新疆向西开放并不是线性扩张，而是受到政策与冲击共同塑造的多维波动过程。",
        "正文",
        "原论文趋势类图",
        "否",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

