from __future__ import annotations

import pandas as pd

from common import LOGS, TABLES, get_logger


def run_stub(module_name: str, expected_outputs: list[str]) -> None:
    logger = get_logger(f"{module_name}.log")
    logger.warning("%s 尚未在本轮完全实现，已保留模块接口与失败日志。", module_name)
    for output in expected_outputs:
        if output.endswith(".csv"):
            pd.DataFrame([{"status": "not_implemented_yet", "module": module_name}]).to_csv(TABLES / output, index=False, encoding="utf-8-sig")
        elif output.endswith(".txt") or output.endswith(".md"):
            (TABLES / output).write_text(f"{module_name}: not implemented yet\n", encoding="utf-8")
        elif output.endswith(".xlsx"):
            pd.DataFrame([{"status": "not_implemented_yet", "module": module_name}]).to_excel(TABLES / output, index=False)
    raise NotImplementedError(f"{module_name} not implemented yet")

