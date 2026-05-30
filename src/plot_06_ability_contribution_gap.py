from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from plot_style import DIMENSION_COLORS, DIMENSION_LABELS, FIGURES_DIR, TYPE_COLORS, conclusion_title, despine, save_figure, setup_style, write_figure_md


def main():
    setup_style()
    ability = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "ability_scores_entropy_global.csv")
    contrib = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "contribution_total.csv")
    contrib = contrib[(contrib["score_method"] == "entropy_global") & (contrib["outcome"] == "trade_total")]

    a_long = ability.groupby("region", as_index=False)[["gateway", "transport", "commerce", "processing", "resource", "policy"]].mean()
    a_long = a_long.melt(id_vars="region", var_name="dimension", value_name="ability")
    c_long = contrib.groupby(["region", "dimension"], as_index=False)["contribution"].mean()
    df = a_long.merge(c_long, on=["region", "dimension"], how="left").fillna(0.0)
    df["ability_rank"] = df.groupby("region")["ability"].rank(ascending=False, method="first")
    df["contrib_rank"] = df.groupby("region")["contribution"].rank(ascending=False, method="first")
    df["gap"] = df["contrib_rank"] - df["ability_rank"]
    select = df.loc[df.groupby("region")["gap"].apply(lambda s: s.abs().idxmax())].copy()
    select["type"] = select["gap"].apply(lambda x: "优势闲置型" if x > 0 else "生存支柱型")
    select = select.sort_values("gap", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9, 6.8))
    y = range(len(select))
    for i, row in select.iterrows():
        ax.plot([row["ability_rank"], row["contrib_rank"]], [i, i], color="#B0B0B0", linewidth=1.5, zorder=1)
        ax.scatter(row["ability_rank"], i, s=80, color=DIMENSION_COLORS[row["dimension"]], edgecolors="white", zorder=3)
        face = DIMENSION_COLORS[row["dimension"]] if row["type"] == "生存支柱型" else "white"
        ax.scatter(row["contrib_rank"], i, s=80, facecolors=face, edgecolors=DIMENSION_COLORS[row["dimension"]], linewidths=2, zorder=3)
        ax.text(3.15, i, f"{row['region']}（{DIMENSION_LABELS[row['dimension']]}）", va="center", fontsize=9)
    ax.set_yticks(list(y))
    ax.set_yticklabels([""] * len(select))
    ax.set_xticks([1, 2, 3, 4, 5, 6])
    ax.set_xlim(0.8, 6.8)
    ax.invert_yaxis()
    conclusion_title(ax, "最强能力并不总是最重要贡献：部分节点存在明显优势闲置", "左侧为能力排名，右侧为贡献排名；空心点表示优势闲置，实心点表示生存支柱")
    ax.set_xlabel("维度排名（1=最强）")
    despine(ax)
    path = FIGURES_DIR / "02_contribution" / "ability_contribution_gap"
    save_figure(fig, path)
    write_figure_md(
        path,
        "能力—贡献错位哑铃图",
        "展示各地区能力最强维度与贡献最强维度之间的错位程度。",
        "部分地区的核心能力没有转化为核心贡献，同时也有一些弱能力维度反而承担了主要贡献。",
        "该图用于支撑优势闲置与生存支柱的节点识别。",
        "正文",
        "原论文能力贡献错位图",
        "是",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
