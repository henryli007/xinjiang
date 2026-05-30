from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from plot_style import DIMENSION_LABELS, DIMENSION_ORDER, FIGURES_DIR, conclusion_title, save_figure, setup_style, write_figure_md


MODEL_ORDER = ["RandomForest", "XGBoost", "LightGBM", "Lasso", "Ridge", "ElasticNet"]


def main():
    setup_style()
    df = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "permutation_importance.csv")
    df = df[df["feature"].isin(DIMENSION_ORDER)].copy()
    avg = df.groupby(["model", "feature"], as_index=False)["permutation_importance"].mean()
    mat = avg.pivot(index="feature", columns="model", values="permutation_importance").reindex(index=DIMENSION_ORDER, columns=MODEL_ORDER)
    mat = mat.apply(lambda s: 0.0 if s.max(skipna=True) in [0, None] or pd.isna(s.max(skipna=True)) else s / s.max(skipna=True), axis=0)
    mat.index = [DIMENSION_LABELS[x] for x in mat.index]
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    sns.heatmap(mat, cmap=sns.light_palette("#2E8B57", as_cmap=True), linewidths=0.5, linecolor="white", annot=True, fmt=".2f", cbar_kws={"label": "标准化重要性"}, ax=ax)
    conclusion_title(ax, "多模型重要性排序验证关键维度识别的稳健性", "缺失列代表对应模型在当前方法结果中未实际运行")
    ax.set_xlabel("模型")
    ax.set_ylabel("")
    path = FIGURES_DIR / "04_models" / "ml_importance_heatmap"
    save_figure(fig, path)
    write_figure_md(
        path,
        "机器学习重要性热力图",
        "比较不同机器学习模型下六个能力维度的重要性排序。",
        "尽管模型机制不同，但重要性高的维度具有一定稳定性，增强了结论可信度。",
        "该图用于从非参数角度补充面板模型结论。",
        "正文",
        "原论文机器学习补充图",
        "否",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

