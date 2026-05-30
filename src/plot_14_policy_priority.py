from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from plot_style import FIGURES_DIR, TYPE_COLORS, conclusion_title, despine, save_figure, setup_style, write_figure_md


def main():
    setup_style()
    res = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "resilience_priority_index.csv")
    contrib = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "contribution_total.csv")
    ability = pd.read_csv(FIGURES_DIR.parents[0] / "tables" / "ability_scores_entropy_global.csv")
    contrib = contrib[(contrib["score_method"] == "entropy_global") & (contrib["outcome"] == "trade_total")]
    a = ability.groupby("region", as_index=False)[["gateway", "transport", "commerce", "processing", "resource", "policy"]].mean()
    a = a.melt(id_vars="region", var_name="dimension", value_name="ability")
    c = contrib.groupby(["region", "dimension"], as_index=False)["contribution"].mean()
    gap = a.merge(c, on=["region", "dimension"], how="left").fillna(0.0)
    gap["idle_gap"] = (gap["ability"] - gap["contribution"]).clip(lower=0)
    gap = gap.groupby("region", as_index=False).agg(advantage_idle_gap=("idle_gap", "max"), current_open_contribution=("contribution", "sum"))
    base = res.sort_values("node_importance_index", ascending=False).drop_duplicates(subset=["region"]).merge(gap, on="region", how="left")
    q1 = base["node_importance_index"].quantile(0.67)
    q2 = base["advantage_idle_gap"].quantile(0.67)
    def classify(r):
        if r["node_importance_index"] >= q1 and r["advantage_idle_gap"] >= q2:
            return "重点转化节点"
        if r["node_importance_index"] >= q1:
            return "核心保障节点"
        return "潜力培育节点"
    color_map = {"核心保障节点": "#34495E", "重点转化节点": "#C0392B", "潜力培育节点": "#2878B5"}
    base["priority_type"] = base.apply(classify, axis=1)

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    for ptype, sub in base.groupby("priority_type"):
        ax.scatter(sub["node_importance_index"], sub["advantage_idle_gap"], s=120 + 1000 * (sub["current_open_contribution"] / sub["current_open_contribution"].max()), color=color_map[ptype], alpha=0.75, edgecolors="white", linewidths=1.0, label=ptype)
    top = base.sort_values(["priority_type", "node_importance_index"], ascending=[True, False]).head(6)
    for row in top.itertuples():
        ax.text(row.node_importance_index, row.advantage_idle_gap, row.region.replace("市", "").replace("地区", ""), fontsize=9, ha="center", va="center")
    conclusion_title(ax, "政策资源应优先投向高韧性贡献与高转化缺口节点", "横轴为综合韧性重要性，纵轴为优势闲置缺口，气泡大小为当前开放贡献")
    ax.set_xlabel("韧性贡献度/综合重要性")
    ax.set_ylabel("优势闲置缺口")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    despine(ax)
    path = FIGURES_DIR / "07_policy" / "policy_priority_bubble"
    save_figure(fig, path)
    write_figure_md(
        path,
        "政策优先级气泡图",
        "综合韧性、闲置缺口和当前贡献三项信息识别政策投向优先级。",
        "高韧性与高闲置缺口并存的节点更值得优先配置政策资源。",
        "该图用于把方法结果转化为直观的政策排序框架。",
        "正文",
        "原论文政策建议图",
        "是",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()

