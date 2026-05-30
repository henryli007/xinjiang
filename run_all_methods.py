from __future__ import annotations

import importlib.util
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from common import LOGS, ensure_dirs

MODULES = [
    ("01_data_audit.py", "data_audit"),
    ("02_preprocessing.py", "preprocessing"),
    ("03_ability_scoring.py", "ability_scoring"),
    ("04_weight_robustness.py", "weight_robustness"),
    ("05_contribution_matrix.py", "contribution_matrix"),
    ("06_panel_models.py", "panel_models"),
    ("07_ml_importance.py", "ml_importance"),
    ("08_spatial_models.py", "spatial_models"),
    ("09_network_analysis.py", "network_analysis"),
    ("10_qap_mrqap.py", "qap_mrqap"),
    ("11_resilience_simulation.py", "resilience_simulation"),
    ("12_counterfactual_policy.py", "counterfactual_policy"),
    ("13_export_report_tables.py", "export_report_tables"),
]


def load_and_run(script_name: str) -> None:
    path = PROJECT_ROOT / "src" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.main() if hasattr(module, "main") else None


def main() -> None:
    ensure_dirs()
    error_log = LOGS / "error_log.txt"
    summary_log = LOGS / "run_summary.txt"
    results = []
    with open(error_log, "w", encoding="utf-8") as ef:
        for script_name, label in MODULES:
            try:
                load_and_run(script_name)
                results.append((label, "success", ""))
            except Exception as exc:
                ef.write(f"[{label}] {type(exc).__name__}: {exc}\n")
                ef.write(traceback.format_exc())
                ef.write("\n")
                results.append((label, "failed", f"{type(exc).__name__}: {exc}"))
    with open(summary_log, "w", encoding="utf-8") as f:
        f.write("模块运行汇总\n")
        for label, status, reason in results:
            f.write(f"{label}: {status}")
            if reason:
                f.write(f" | {reason}")
            f.write("\n")
        ok = [x[0] for x in results if x[1] == "success"]
        f.write("\n可直接用于论文的结果（当前轮次）:\n")
        for label in ok:
            f.write(f"- {label}\n")


if __name__ == "__main__":
    main()
