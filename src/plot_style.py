from __future__ import annotations

import json
import math
import textwrap
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "outputs" / "tables"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

FONT_PRIORITY = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Noto Sans CJK",
    "Source Han Sans CN",
]

DIMENSION_ORDER = ["gateway", "transport", "commerce", "processing", "resource", "policy"]
DIMENSION_LABELS = {
    "gateway": "门户",
    "transport": "交通",
    "commerce": "商贸",
    "processing": "加工",
    "resource": "资源",
    "policy": "政策",
}
DIMENSION_LONG_LABELS = {
    "gateway": "门户能力",
    "transport": "交通能力",
    "commerce": "商贸能力",
    "processing": "加工能力",
    "resource": "资源能力",
    "policy": "政策能力",
}
DIMENSION_SHORT = {
    "gateway": "门",
    "transport": "交",
    "commerce": "贸",
    "processing": "加",
    "resource": "资",
    "policy": "政",
}
DIMENSION_COLORS = {
    "gateway": "#C0392B",
    "transport": "#2878B5",
    "commerce": "#2E8B57",
    "processing": "#E67E22",
    "resource": "#8E6B3A",
    "policy": "#7D3C98",
}
TYPE_COLORS = {
    "综合型": "#34495E",
    "优势兑现型": "#C0392B",
    "优势闲置型": "#E67E22",
    "生存支柱型": "#2878B5",
    "边缘型": "#95A5A6",
    "王牌维度": "#C0392B",
    "优势闲置维度": "#E67E22",
    "生存支柱维度": "#2878B5",
    "边缘维度": "#95A5A6",
}
DEFAULT_SIZE = {
    "single": (7, 4.5),
    "double": (10, 4.5),
    "small_multiples_2x3": (12, 7.5),
    "small_multiples_3x5": (14, 9),
}
DEFAULT_DPI = 300


def detect_chinese_font() -> str | None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for font in FONT_PRIORITY:
        if font in available:
            return font
    return None


def setup_style() -> str | None:
    font = detect_chinese_font()
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": "#333333",
            "axes.titlesize": 14,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "text.color": "#333333",
            "axes.grid": True,
            "grid.color": "#D9D9D9",
            "grid.alpha": 0.30,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
            "savefig.dpi": DEFAULT_DPI,
            "figure.dpi": DEFAULT_DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        }
    )
    if font:
        mpl.rcParams["font.sans-serif"] = [font]
        mpl.rcParams["font.family"] = "sans-serif"
    return font


def figure_size(kind: str = "single") -> tuple[float, float]:
    return DEFAULT_SIZE.get(kind, DEFAULT_SIZE["single"])


def new_figure(kind: str = "single", nrows: int = 1, ncols: int = 1, **kwargs):
    size = kwargs.pop("figsize", figure_size(kind))
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=size,
        constrained_layout=False,
        **kwargs,
    )
    return fig, axes


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    ax.tick_params(colors="#333333")


def add_note(ax, note: str):
    wrapped = "\n".join(textwrap.wrap(note, width=80))
    ax.text(
        0.0,
        -0.18,
        wrapped,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
        color="#555555",
    )


def conclusion_title(ax, title: str, subtitle: str | None = None):
    title = "\n".join(textwrap.wrap(title, width=24))
    ax.set_title("")
    ax.text(
        0.0,
        1.10,
        title,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
        color="#333333",
        clip_on=False,
    )
    if subtitle:
        ax.text(
            0.0,
            1.02,
            subtitle,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=12,
            color="#666666",
        )


def save_figure(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for ext in [".png", ".pdf", ".svg"]:
        fig.savefig(path.with_suffix(ext), bbox_inches="tight", dpi=DEFAULT_DPI)


def write_figure_md(
    path: Path,
    title: str,
    what: str,
    finding: str,
    interpretation: str,
    placement: str,
    replace_figure: str | None = None,
    manual_tweak: str = "否",
):
    content = [
        f"# {title}",
        "",
        f"- 图表达什么：{what}",
        f"- 图中最重要的发现：{finding}",
        f"- 论文中如何解释：{interpretation}",
        f"- 建议放置位置：{placement}",
    ]
    if replace_figure:
        content.append(f"- 替代原论文哪一张图：{replace_figure}")
    content.append(f"- 是否必须人工微调：{manual_tweak}")
    path.with_suffix(".md").write_text("\n".join(content), encoding="utf-8")


def load_ability(method: str = "entropy_global") -> pd.DataFrame:
    df = pd.read_csv(TABLES_DIR / f"ability_scores_{method}.csv")
    return df


def get_region_short_name(name: str) -> str:
    mapping = {
        "乌鲁木齐市": "乌鲁木齐",
        "博尔塔拉蒙古自治州": "博州",
        "昌吉回族自治州": "昌吉州",
        "吐鲁番市": "吐鲁番",
        "巴音郭楞蒙古自治州": "巴州",
        "伊犁哈萨克自治州": "伊犁州直",
        "克孜勒苏柯尔克孜自治州": "克州",
    }
    return mapping.get(name, name.replace("市", "").replace("地区", "").replace("自治州", "州"))


def normalized_dimension_table(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in value_cols:
        s = pd.to_numeric(out[col], errors="coerce")
        lo, hi = s.min(), s.max()
        out[col] = 0.0 if pd.isna(lo) or pd.isna(hi) or hi == lo else (s - lo) / (hi - lo)
    return out


def average_ability(method: str = "entropy_global") -> pd.DataFrame:
    ability = load_ability(method)
    avg = ability.groupby("region", as_index=False)[DIMENSION_ORDER + ["composite_score"]].mean()
    return avg


def region_positions_from_geojson() -> dict[str, tuple[float, float]]:
    import geopandas as gpd

    geo_path = PROJECT_ROOT / "data_raw" / "maps" / "新疆地州市_15.geojson"
    gdf = gpd.read_file(geo_path)
    gdf["centroid"] = gdf.geometry.representative_point()
    xs = gdf["centroid"].x
    ys = gdf["centroid"].y
    x_min, x_max = xs.min(), xs.max()
    y_min, y_max = ys.min(), ys.max()
    positions = {}
    for _, row in gdf.iterrows():
        c = row["centroid"]
        nx = (float(c.x) - x_min) / (x_max - x_min) if x_max != x_min else 0.5
        ny = (float(c.y) - y_min) / (y_max - y_min) if y_max != y_min else 0.5
        positions[row["name"]] = (nx, ny)
    return positions


def ensure_figure_dirs():
    dirs = [
        FIGURES_DIR / "01_ability",
        FIGURES_DIR / "02_contribution",
        FIGURES_DIR / "03_quadrant",
        FIGURES_DIR / "04_models",
        FIGURES_DIR / "05_spatial",
        FIGURES_DIR / "06_network",
        FIGURES_DIR / "07_policy",
        FIGURES_DIR / "08_appendix",
    ]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def export_positions_json(positions: dict[str, tuple[float, float]], path: Path):
    path.write_text(json.dumps(positions, ensure_ascii=False, indent=2), encoding="utf-8")
