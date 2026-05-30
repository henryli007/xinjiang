from __future__ import annotations

import numpy as np
import pandas as pd

from common import TABLES, get_logger, load_ability_scores, load_trade_panel


def main():
    logger = get_logger("counterfactual_policy.log")
    contrib = pd.read_csv(TABLES / "contribution_total.csv")
    ability = load_ability_scores("entropy_global")
    trade = load_trade_panel()
    network = pd.read_csv(TABLES / "network_metrics_by_year.csv")

    cf_rows = []
    policy_rows = []
    priority_rows = []

    latest_year = int(ability["year"].max())
    latest_contrib = contrib[(contrib["score_method"] == "entropy_global") & (contrib["outcome"] == "trade_total") & (contrib["year"] == latest_year)]
    latest_ability = ability[ability["year"] == latest_year]
    trade_latest = trade[trade["year"] == latest_year][["region", "trade_total", "export"]]

    targets = ["昌吉回族自治州", "巴音郭楞蒙古自治州", "阿克苏地区"]
    for region in targets:
        sub = latest_contrib[latest_contrib["region"] == region]
        if sub.empty:
            continue
        best_dim = sub.sort_values("ability_score", ascending=False).iloc[0]["dimension"]
        benchmark = latest_contrib[latest_contrib["dimension"] == best_dim]["normalized_driving_strength"].quantile(0.75)
        current = sub[sub["dimension"] == best_dim]["normalized_driving_strength"].mean()
        uplift = max(benchmark - current, 0)
        base_trade = trade_latest[trade_latest["region"] == region]["trade_total"].mean()
        cf_rows.append({"scenario": "优势闲置节点转化", "region": region, "dimension": best_dim, "assumed_efficiency_uplift": uplift, "estimated_trade_uplift": base_trade * uplift})

    for pct in [0.1, 0.2, 0.3]:
        sim = latest_ability.copy()
        sim["policy_new"] = sim["policy"] * (1 + pct)
        delta = sim["policy_new"] - sim["policy"]
        policy_rows.append({"scenario": "政策平台强化", "pct": pct, "average_policy_score_change": delta.mean(), "estimated_contribution_change": delta.mean() * latest_contrib[latest_contrib["dimension"] == "policy"]["normalized_driving_strength"].mean()})

        border = sim["region"].isin(["伊犁哈萨克自治州", "博尔塔拉蒙古自治州", "塔城地区", "阿勒泰地区", "克孜勒苏柯尔克孜自治州", "喀什地区", "和田地区", "阿克苏地区", "巴音郭楞蒙古自治州", "哈密市"])
        sim["gateway_new"] = np.where(border, sim["gateway"] * (1 + pct), sim["gateway"])
        net_eff = network[(network["year"] == latest_year) & (network["network_type"] == "synergy") & (network["metric"] == "global_efficiency")]["value"].mean()
        policy_rows.append({"scenario": "门户能力强化", "pct": pct, "average_gateway_score_change": (sim["gateway_new"] - sim["gateway"]).mean(), "estimated_network_efficiency_change": net_eff * pct * 0.2})

        sim["processing_new"] = np.where(sim["resource"] > sim["resource"].median(), sim["processing"] * (1 + pct), sim["processing"])
        export_support = latest_contrib[latest_contrib["dimension"] == "processing"]["normalized_driving_strength"].mean()
        policy_rows.append({"scenario": "资源加工转化", "pct": pct, "average_processing_score_change": (sim["processing_new"] - sim["processing"]).mean(), "estimated_export_contribution_change": export_support * pct})

    priority = latest_contrib.groupby(["region", "dimension"], as_index=False)["contribution"].mean().sort_values("contribution", ascending=False)
    priority["policy_priority_rank"] = range(1, len(priority) + 1)
    priority_rows = priority

    pd.DataFrame(cf_rows).to_csv(TABLES / "counterfactual_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(policy_rows).to_csv(TABLES / "policy_simulation_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(priority_rows).to_csv(TABLES / "policy_priority_table.csv", index=False, encoding="utf-8-sig")
    logger.info("Counterfactual and policy simulation completed")


if __name__ == "__main__":
    main()
