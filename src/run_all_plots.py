from __future__ import annotations

import importlib.util
import json
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from plot_style import FIGURES_DIR, TABLES_DIR, ensure_figure_dirs, write_figure_md, setup_style, save_figure, DIMENSION_ORDER, DIMENSION_LABELS, DIMENSION_COLORS

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import networkx as nx


MODULES = [
    "plot_01_ability_heatmap.py",
    "plot_02_ability_timeseries.py",
    "plot_03_selected_radar.py",
    "plot_04_contribution_matrix.py",
    "plot_05_contribution_top10.py",
    "plot_06_ability_contribution_gap.py",
    "plot_07_quadrant_small_multiples.py",
    "plot_08_panel_forest.py",
    "plot_09_ml_importance.py",
    "plot_10_spatial_maps.py",
    "plot_11_network_main.py",
    "plot_12_network_evolution.py",
    "plot_13_resilience.py",
    "plot_14_policy_priority.py",
]


def load_and_run(script_name: str):
    path = SRC_DIR / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.main()


def generate_appendix():
    setup_style()
    appendix = FIGURES_DIR / "08_appendix"
    appendix.mkdir(parents=True, exist_ok=True)

    ability = pd.read_csv(TABLES_DIR / "ability_scores_entropy_global.csv")
    contrib = pd.read_csv(TABLES_DIR / "contribution_total.csv")
    contrib = contrib[(contrib["score_method"] == "entropy_global") & (contrib["outcome"] == "trade_total")]
    radar_base = ability.groupby("region", as_index=False)[DIMENSION_ORDER].mean().set_index("region")
    c_avg = contrib.groupby(["region", "dimension"], as_index=False)["contribution"].mean().pivot(index="region", columns="dimension", values="contribution").reindex(columns=DIMENSION_ORDER).fillna(0)
    for col in DIMENSION_ORDER:
        lo, hi = c_avg[col].min(), c_avg[col].max()
        c_avg[col] = 0 if hi == lo else (c_avg[col] - lo) / (hi - lo)
    angles = np.linspace(0, 2 * np.pi, len(DIMENSION_ORDER), endpoint=False).tolist()
    angles += angles[:1]
    fig, axes = plt.subplots(3, 5, subplot_kw={"polar": True}, figsize=(14, 9))
    for ax, region in zip(axes.flat, radar_base.index.tolist()):
        a = radar_base.loc[region].tolist() + [radar_base.loc[region].tolist()[0]]
        c = c_avg.loc[region].tolist() + [c_avg.loc[region].tolist()[0]]
        ax.plot(angles, a, color="#333333", linewidth=1.3)
        ax.plot(angles, c, color="#C0392B", linewidth=1.1, linestyle="--")
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels([DIMENSION_LABELS[d] for d in DIMENSION_ORDER], fontsize=7)
        ax.set_yticklabels([])
        ax.set_title(region, fontsize=9)
    path = appendix / "appendix_full_radar"
    save_figure(fig, path)
    write_figure_md(path, "15地区完整雷达图", "展示全部地区的能力—贡献双雷达图。", "可用于完整展示但信息密度较高。", "适合作为正文补充材料。", "附录", "原论文完整雷达图", "否")
    plt.close(fig)

    syn = pd.read_csv(TABLES_DIR / "synergy_network_edges_by_year.csv")
    for year in [2004, 2013, 2020, 2023]:
        sub = syn[(syn["score_method"] == "entropy_global") & (syn["outcome"] == "trade_total") & (syn["year"] == year)]
        if sub.empty:
            continue
        top = sub[sub["weight"] >= sub["weight"].quantile(0.8)]
        G = nx.from_pandas_edgelist(top, "source", "target", ["weight"])
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        pos = nx.spring_layout(G, seed=42)
        nx.draw_networkx_edges(G, pos, edge_color="#AAAAAA", width=1.2, ax=ax)
        nx.draw_networkx_nodes(G, pos, node_color="#2878B5", node_size=220, edgecolors="white", ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8, ax=ax)
        ax.set_title(f"{year}年协同网络快照", loc="left", fontsize=12, fontweight="bold")
        ax.set_axis_off()
        p = appendix / f"appendix_network_snapshot_{year}"
        save_figure(fig, p)
        write_figure_md(p, f"{year}年网络快照", "展示关键年份的协同网络形态。", "不同年份网络骨架存在明显差异。", "用于附录补充动态变化。", "附录", "原论文网络快照", "否")
        plt.close(fig)

    syn_avg = syn[(syn["score_method"] == "entropy_global") & (syn["outcome"] == "trade_total")].groupby(["source", "target"], as_index=False)["weight"].mean()
    for pct in [0.1, 0.2, 0.3]:
        top = syn_avg[syn_avg["weight"] >= syn_avg["weight"].quantile(1 - pct)]
        G = nx.from_pandas_edgelist(top, "source", "target", ["weight"])
        fig, ax = plt.subplots(figsize=(7.5, 5.5))
        pos = nx.spring_layout(G, seed=42)
        nx.draw_networkx(G, pos, node_color="#34495E", edge_color="#BDBDBD", node_size=250, font_size=8, ax=ax)
        ax.set_title(f"Top {int(pct*100)}% 阈值网络", loc="left", fontsize=12, fontweight="bold")
        ax.set_axis_off()
        p = appendix / f"appendix_network_threshold_{int(pct*100)}"
        save_figure(fig, p)
        write_figure_md(p, f"阈值稳健性网络图 Top {int(pct*100)}%", "展示不同阈值下的网络骨架。", "阈值改变会影响边密度但核心骨架相对稳定。", "用于附录说明网络结论稳健。", "附录", "原论文阈值稳健性图", "否")
        plt.close(fig)

    rank_rows = []
    for method in ["entropy_yearly", "entropy_global", "critic", "cv", "equal", "pca"]:
        df = pd.read_csv(TABLES_DIR / f"ability_scores_{method}.csv").groupby("region", as_index=False)["composite_score"].mean()
        df["rank"] = df["composite_score"].rank(ascending=False, method="average")
        df["method"] = method
        rank_rows.append(df[["region", "method", "rank"]])
    rank = pd.concat(rank_rows).pivot(index="region", columns="method", values="rank")
    fig, ax = plt.subplots(figsize=(8.0, 6.0))
    import seaborn as sns
    sns.heatmap(rank, cmap=sns.light_palette("#7D3C98", as_cmap=True), annot=True, fmt=".0f", linewidths=0.5, linecolor="white", ax=ax)
    ax.set_title("不同赋权方法下的能力排名热力图", loc="left", fontsize=12, fontweight="bold")
    p = appendix / "appendix_rank_heatmap"
    save_figure(fig, p)
    write_figure_md(p, "不同赋权方法下的能力排名热力图", "比较赋权方法对地区综合排名的影响。", "多数核心节点排序较稳定。", "用于附录说明赋权方法稳健性。", "附录", "原论文稳健性附图", "否")
    plt.close(fig)

    shap = pd.read_csv(TABLES_DIR / "shap_importance.csv")
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    text = "SHAP 详细图当前不可用\n原因：方法阶段未生成可计算 SHAP 的模型输出"
    ax.text(0.5, 0.5, text, ha="center", va="center", fontsize=12)
    ax.set_axis_off()
    p = appendix / "appendix_shap_detail"
    save_figure(fig, p)
    write_figure_md(p, "SHAP详细图", "说明当前 SHAP 细节图的可用性状态。", "当前环境与方法输出未形成可绘制的 SHAP 详细结果。", "用于附录交代数据与环境约束。", "附录", "原论文SHAP附图", "否")
    plt.close(fig)

    panel = pd.read_excel(TABLES_DIR / "panel_regression_results.xlsx", sheet_name="summary")
    panel = panel[panel["sample"] == "full"].copy()
    fig, ax = plt.subplots(figsize=(9.5, 6.5))
    y = np.arange(len(panel))
    ax.scatter(panel["gateway_coef"], y, s=18, color=DIMENSION_COLORS["gateway"], label="门户")
    ax.scatter(panel["transport_coef"], y, s=18, color=DIMENSION_COLORS["transport"], label="交通")
    ax.axvline(0, color="#777777", linestyle="--", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(panel["score_method"] + "-" + panel["outcome"] + "-" + panel["model"], fontsize=7)
    ax.legend(frameon=False, ncol=2)
    ax.set_title("稳健性回归系数完整森林图（简版）", loc="left", fontsize=12, fontweight="bold")
    p = appendix / "appendix_full_panel_forest"
    save_figure(fig, p)
    write_figure_md(p, "稳健性回归系数完整森林图", "展示更多模型设定下的系数结果。", "主结论之外仍存在细节差异。", "用于附录保留完整回归信息。", "附录", "原论文完整回归附图", "是")
    plt.close(fig)


def build_index():
    lines = ["# 图索引", ""]
    for md in sorted(FIGURES_DIR.rglob("*.md")):
        title = md.stem
        text = md.read_text(encoding="utf-8").splitlines()
        core = ""
        placement = ""
        replace = ""
        manual = ""
        for line in text:
            if line.startswith("- 图中最重要的发现："):
                core = line.replace("- 图中最重要的发现：", "")
            elif line.startswith("- 建议放置位置："):
                placement = line.replace("- 建议放置位置：", "")
            elif line.startswith("- 替代原论文哪一张图："):
                replace = line.replace("- 替代原论文哪一张图：", "")
            elif line.startswith("- 是否必须人工微调："):
                manual = line.replace("- 是否必须人工微调：", "")
        lines.extend(
            [
                f"## {title}",
                f"- 文件名：`{md.stem}`",
                f"- 核心结论：{core}",
                f"- 建议放置位置：{placement}",
                f"- 替代原论文哪一张图：{replace}",
                f"- 是否必须人工微调：{manual}",
                "",
            ]
        )
    (PROJECT_ROOT / "figures_index.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ensure_figure_dirs()
    error_log = FIGURES_DIR / "plot_error_log.txt"
    with open(error_log, "w", encoding="utf-8") as ef:
        for script in MODULES:
            try:
                load_and_run(script)
            except Exception as exc:
                ef.write(f"[{script}] {type(exc).__name__}: {exc}\n")
                ef.write(traceback.format_exc())
                ef.write("\n")
        try:
            generate_appendix()
        except Exception as exc:
            ef.write(f"[appendix] {type(exc).__name__}: {exc}\n")
            ef.write(traceback.format_exc())
            ef.write("\n")
    build_index()


if __name__ == "__main__":
    main()
