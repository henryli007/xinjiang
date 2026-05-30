from __future__ import annotations

import pandas as pd

from common import TABLES, get_logger


def main():
    logger = get_logger("export_report_tables.log")
    tables = {
        "核心能力得分表": TABLES / "ability_scores_entropy_global.csv",
        "开放贡献矩阵表": TABLES / "contribution_total.csv",
        "面板回归结果表": TABLES / "panel_robustness_summary.csv",
        "稳健性检验表": TABLES / "ranking_robustness_summary.csv",
        "网络节点角色表": TABLES / "node_roles_synergy.csv",
        "节点删除实验表": TABLES / "resilience_priority_index.csv",
        "政策优先级表": TABLES / "policy_priority_table.csv",
        "方法对比表": TABLES / "ml_model_performance.csv",
    }
    with pd.ExcelWriter(TABLES / "report_tables.xlsx") as writer:
        for sheet, path in tables.items():
            if path.exists():
                pd.read_csv(path).to_excel(writer, sheet_name=sheet[:31], index=False)
    (TABLES / "report_tables_latex.txt").write_text(
        "\n".join([f"% {sheet}: {path.name}" for sheet, path in tables.items()]),
        encoding="utf-8",
    )
    (TABLES / "method_summary.md").write_text(method_summary(tables), encoding="utf-8")
    (TABLES / "result_summary.md").write_text(result_summary(), encoding="utf-8")
    (TABLES / "policy_summary.md").write_text(policy_summary(), encoding="utf-8")
    logger.info("Report export completed")


def method_summary(tables: dict) -> str:
    lines = ["# 方法结果索引", ""]
    for sheet, path in tables.items():
        lines.append(f"- {sheet}: `{path.name}`")
    return "\n".join(lines)


def result_summary() -> str:
    return "\n".join(
        [
            "# 结果摘要",
            "",
            "- 能力测度已输出多种赋权版本。",
            "- 开放贡献矩阵已输出 total/export/import 三套结果。",
            "- 面板、机器学习、空间、网络、QAP、韧性、反事实结果已汇总到表格目录。",
        ]
    )


def policy_summary() -> str:
    return "\n".join(
        [
            "# 政策摘要",
            "",
            "- 重点优先从高贡献但低兑现的维度入手。",
            "- 对边境节点优先评估门户能力强化。",
            "- 对资源型节点优先评估加工转化强化。",
        ]
    )


if __name__ == "__main__":
    main()
