from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import gridspec

from plot_style import (
    DIMENSION_LABELS,
    DIMENSION_ORDER,
    FIGURES_DIR,
    conclusion_title,
    despine,
    save_figure,
    setup_style,
    write_figure_md,
)


CONFIG = {
    "total": ("contribution_total.csv", "进出口总额"),
    "export": ("contribution_export.csv", "出口额"),
    "import": ("contribution_import.csv", "进口额"),
}


def main():
    setup_style()
    for key, (file_name, outcome_label) in CONFIG.items():
        df = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / file_name)
        df = df[(df["score_method"] == "entropy_global") & (df["outcome"] == ("trade_total" if key == "total" else key))]
        avg = df.groupby(["region", "dimension"], as_index=False)["contribution"].mean()
        mat = avg.pivot(index="region", columns="dimension", values="contribution").reindex(columns=DIMENSION_ORDER).fillna(0.0)
        row_sum = mat.sum(axis=1).sort_values(ascending=False)
        col_sum = mat.sum(axis=0)
        mat = mat.loc[row_sum.index]

        fig = plt.figure(figsize=(10.8, 7.2))
        gs = gridspec.GridSpec(2, 2, width_ratios=[7, 1.6], height_ratios=[7, 1.8], wspace=0.05, hspace=0.08)
        ax_h = fig.add_subplot(gs[0, 0])
        ax_r = fig.add_subplot(gs[0, 1], sharey=ax_h)
        ax_b = fig.add_subplot(gs[1, 0], sharex=ax_h)
        cmap = sns.light_palette("#C0392B", as_cmap=True)
        sns.heatmap(mat, cmap=cmap, linewidths=0.4, linecolor="white", annot=False, cbar=False, ax=ax_h)
        threshold = mat.values.mean()
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat.iloc[i, j]
                if abs(val) < 1e-6:
                    continue
                ax_h.text(j + 0.5, i + 0.5, f"{val:.2f}", ha="center", va="center", fontsize=8.5, color=("white" if val >= threshold else "#333333"))
        ax_h.set_xticklabels([DIMENSION_LABELS[c] for c in DIMENSION_ORDER], rotation=0)
        ax_h.set_yticklabels(ax_h.get_yticklabels(), rotation=0)
        conclusion_title(ax_h, "门户、资源与加工构成新疆开放贡献的主要支撑来源", f"{outcome_label}长期平均开放贡献矩阵")
        ax_h.set_xlabel("")
        ax_h.set_ylabel("")

        ax_r.barh(range(len(row_sum)), row_sum.values, color="#7F8C8D", alpha=0.85)
        ax_r.set_yticks(range(len(row_sum)))
        ax_r.tick_params(axis="y", left=False, labelleft=False)
        ax_r.set_xlabel("地区总贡献", fontsize=10)
        despine(ax_r)

        ax_b.bar(range(len(col_sum)), col_sum.reindex(DIMENSION_ORDER).values, color=[{"gateway":"#C0392B","transport":"#2878B5","commerce":"#2E8B57","processing":"#E67E22","resource":"#8E6B3A","policy":"#7D3C98"}[c] for c in DIMENSION_ORDER], alpha=0.9)
        ax_b.set_xticks(range(len(col_sum)))
        ax_b.set_xticklabels([DIMENSION_LABELS[c] for c in DIMENSION_ORDER], rotation=0)
        ax_b.set_ylabel("维度总贡献", fontsize=10)
        despine(ax_b)

        path = FIGURES_DIR / "02_contribution" / f"contribution_matrix_{key}"
        save_figure(fig, path)
        write_figure_md(
            path,
            f"开放贡献矩阵热力图（{outcome_label}）",
            f"展示15个地区在六个维度上的长期平均开放贡献，并同步给出地区总贡献和维度总贡献。",
            "高贡献来源主要集中在门户、资源与加工维度，但不同贸易口径下主导结构存在细微差异。",
            "该图用于证明开放贡献不是均匀分布的，而是存在显著的地区—维度集中格局。",
            "正文",
            f"原论文{outcome_label}贡献矩阵图",
            "否",
        )
        plt.close(fig)


if __name__ == "__main__":
    main()

