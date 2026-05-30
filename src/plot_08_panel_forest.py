from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

from plot_style import DIMENSION_COLORS, DIMENSION_LABELS, DIMENSION_ORDER, FIGURES_DIR, conclusion_title, despine, save_figure, setup_style, write_figure_md


OUTCOME_LABELS = {"ln_trade_total": "进出口总额", "ln_export": "出口额", "ln_import": "进口额"}
MARKERS = {"ln_trade_total": "o", "ln_export": "s", "ln_import": "^"}


def main():
    setup_style()
    df = pd.read_excel(FIGURES_DIR.parents[0] / "tables" / "panel_regression_results.xlsx", sheet_name="summary")
    df = df[(df["score_method"] == "entropy_global") & (df["sample"] == "full") & (df["model"] == "twoway_fe")].copy()
    rows = []
    for outcome in OUTCOME_LABELS:
        sub = df[df["outcome"] == outcome]
        if sub.empty:
            continue
        row = sub.iloc[0]
        for dim in DIMENSION_ORDER:
            coef = row[f"{dim}_coef"]
            pval = row[f"{dim}_pvalue"]
            z = norm.isf(max(pval, 1e-12) / 2) if pd.notna(pval) and pval > 0 else np.nan
            se = abs(coef / z) if pd.notna(z) and z not in [0, np.inf] else np.nan
            rows.append(
                {
                    "outcome": outcome,
                    "dimension": dim,
                    "coef": coef,
                    "pvalue": pval,
                    "low": coef - 1.96 * se if pd.notna(se) else np.nan,
                    "high": coef + 1.96 * se if pd.notna(se) else np.nan,
                    "significant": int(pd.notna(pval) and pval < 0.05),
                }
            )
    plot_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8.8, 5.6))
    ybase = np.arange(len(DIMENSION_ORDER))
    offsets = {"ln_trade_total": -0.18, "ln_export": 0.0, "ln_import": 0.18}
    for outcome, marker in MARKERS.items():
        sub = plot_df[plot_df["outcome"] == outcome]
        ys = [ybase[DIMENSION_ORDER.index(d)] + offsets[outcome] for d in sub["dimension"]]
        for y, row in zip(ys, sub.itertuples()):
            ax.plot([row.low, row.high], [y, y], color="#999999", linewidth=1.2, zorder=1)
            ax.scatter(
                row.coef,
                y,
                marker=marker,
                s=58,
                facecolors=("#333333" if row.significant else "white"),
                edgecolors="#333333",
                linewidths=1.2,
                zorder=3,
                label=OUTCOME_LABELS[outcome] if y == ys[0] else None,
            )
    ax.axvline(0, color="#777777", linestyle="--", linewidth=1.0)
    ax.set_yticks(ybase)
    ax.set_yticklabels([DIMENSION_LABELS[d] for d in DIMENSION_ORDER])
    conclusion_title(ax, "控制地区与年份差异后，关键能力维度仍保持稳定贸易支撑关系", "点为系数估计，线为近似95%置信区间，实心点表示显著")
    ax.set_xlabel("标准化系数近似值")
    ax.legend(frameon=False, loc="upper right")
    despine(ax)
    path = FIGURES_DIR / "04_models" / "panel_forest_plot"
    save_figure(fig, path)
    write_figure_md(
        path,
        "面板回归森林图",
        "比较三个贸易因变量下六个核心维度的标准化回归系数与显著性。",
        "部分维度在不同贸易口径下方向和强度较为稳定，说明其支撑关系并非单一指标驱动。",
        "该图用于将面板回归结果从表格转化为更易比较的稳健关联证据。",
        "正文",
        "原论文回归结果图",
        "是",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

