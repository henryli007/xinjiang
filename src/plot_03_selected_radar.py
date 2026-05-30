from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from plot_style import (
    DIMENSION_LABELS,
    DIMENSION_ORDER,
    FIGURES_DIR,
    average_ability,
    get_region_short_name,
    save_figure,
    setup_style,
    write_figure_md,
)


TARGETS = [
    "乌鲁木齐市",
    "博尔塔拉蒙古自治州",
    "昌吉回族自治州",
    "吐鲁番市",
    "巴音郭楞蒙古自治州",
    "伊犁哈萨克自治州",
]

DISPLAY_LABELS = ["门户", "交通", "商贸", "加工", "资源", "政策"]


def radar_angles(n: int) -> np.ndarray:
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.concatenate([angles, [angles[0]]])


def style_radar_axis(ax: plt.Axes) -> None:
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.spines["polar"].set_color("#B8C4CE")
    ax.spines["polar"].set_linewidth(1.0)
    ax.set_ylim(0, 1.0)
    rticks = np.arange(0.2, 1.01, 0.2)
    ax.set_yticks(rticks)
    ax.set_yticklabels([f"{v:.1f}" for v in rticks], fontsize=7.5, color="#67727C")
    ax.yaxis.grid(True, color="#D4DDE5", linewidth=0.8, alpha=0.95)
    ax.xaxis.grid(True, color="#E3E8EC", linewidth=0.7, alpha=0.9)
    ticks = np.linspace(0, 2 * np.pi, len(DISPLAY_LABELS), endpoint=False)
    ax.set_xticks(ticks)
    ax.set_xticklabels(DISPLAY_LABELS, fontsize=9, color="#2F3B43")
    ax.patch.set_alpha(0.0)


def region_title(region: str, ability_row: pd.Series, contrib_row: pd.Series) -> str:
    best_a = ability_row.idxmax()
    best_c = contrib_row.idxmax()
    short = get_region_short_name(region)
    if best_a == best_c:
        return f"{short}\n{DIMENSION_LABELS[best_c]}优势兑现"
    return f"{short}\n{DIMENSION_LABELS[best_a]}-{DIMENSION_LABELS[best_c]}错位"


def load_contribution_profile() -> pd.DataFrame:
    contrib = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "contribution_total.csv")
    contrib = contrib[
        (contrib["score_method"] == "entropy_global")
        & (contrib["outcome"] == "trade_total")
    ].copy()
    contrib_avg = contrib.groupby(["region", "dimension"], as_index=False)["contribution"].mean()
    contrib_wide = (
        contrib_avg.pivot(index="region", columns="dimension", values="contribution")
        .reindex(columns=DIMENSION_ORDER)
        .fillna(0.0)
    )
    flat = contrib_wide.to_numpy(dtype=float)
    lo = np.nanmin(flat)
    hi = np.nanmax(flat)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi == lo:
        return contrib_wide * 0.0
    return (contrib_wide - lo) / (hi - lo)


def draw_panel(ax: plt.Axes, region: str, ability: pd.DataFrame, contrib: pd.DataFrame) -> None:
    style_radar_axis(ax)
    angles = radar_angles(len(DISPLAY_LABELS))
    ability_vals = ability.loc[region, DIMENSION_ORDER].to_numpy(dtype=float)
    contrib_vals = contrib.loc[region, DIMENSION_ORDER].to_numpy(dtype=float)
    ability_closed = np.concatenate([ability_vals, [ability_vals[0]]])
    contrib_closed = np.concatenate([contrib_vals, [contrib_vals[0]]])

    ax.plot(angles, ability_closed, color="#1F6AA5", linewidth=2.0, zorder=3)
    ax.fill(angles, ability_closed, color="#6FAED9", alpha=0.22, zorder=2)
    ax.plot(angles, contrib_closed, color="#D97745", linewidth=2.0, linestyle="--", zorder=4)
    ax.fill(angles, contrib_closed, color="#F1B28A", alpha=0.13, zorder=1)
    ax.scatter(angles[:-1], ability_vals, s=14, color="#14517B", zorder=5)

    ax.tick_params(axis="x", pad=8)
    ax.set_title(region_title(region, ability.loc[region], contrib.loc[region]), y=1.17, fontsize=10.0, color="#24313A")


def main():
    setup_style()
    ability = average_ability("entropy_global").set_index("region")
    contrib = load_contribution_profile()

    fig = plt.figure(figsize=(12.2, 8.7))
    fig.patch.set_facecolor("white")
    axes = [fig.add_subplot(2, 3, i + 1, polar=True) for i in range(6)]

    for ax, region in zip(axes, TARGETS):
        draw_panel(ax, region, ability, contrib)

    handles = [
        plt.Line2D([0], [0], color="#1F6AA5", linewidth=2.2, label="能力得分"),
        plt.Line2D([0], [0], color="#D97745", linewidth=2.2, linestyle="--", label="贡献得分"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 0.985),
        fontsize=10,
        handlelength=2.6,
        columnspacing=2.4,
    )
    fig.text(
        0.02,
        0.975,
        "典型节点的能力基础与贡献兑现呈现明显分化",
        ha="left",
        va="top",
        fontsize=15,
        fontweight="bold",
        color="#333333",
    )
    fig.text(
        0.02,
        0.945,
        "圆形双雷达突出“长板能力”与“现实贡献”并不总是一致，这也是后续优势转化分析的切入点",
        ha="left",
        va="top",
        fontsize=10.5,
        color="#666666",
    )
    fig.subplots_adjust(left=0.05, right=0.98, top=0.80, bottom=0.05, wspace=0.20, hspace=0.48)

    path = FIGURES_DIR / "01_ability" / "selected_radar"
    save_figure(fig, path)
    write_figure_md(
        path,
        "典型地区能力—贡献双雷达图",
        "对比典型地区六维能力基础与开放贡献兑现结构。",
        "博州、伊犁等节点的能力与贡献较为同向，而乌鲁木齐、昌吉、巴州等地区存在明显长板错位。",
        "该图用于将“能力强”与“贡献强”区分开，为后续优势闲置和政策转化分析提供直观证据。",
        "正文",
        "原论文雷达类图",
        "否",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
