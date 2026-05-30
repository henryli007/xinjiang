from __future__ import annotations

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np

from plot_style import DIMENSION_LABELS, DIMENSION_ORDER, FIGURES_DIR, PROJECT_ROOT, average_ability, save_figure, setup_style, write_figure_md


def main():
    setup_style()
    geo_path = PROJECT_ROOT / "data_raw" / "maps" / "新疆地州市_15.geojson"
    gdf = gpd.read_file(geo_path)
    ability = average_ability("entropy_global")
    gdf = gdf.merge(ability, left_on="name", right_on="region", how="left")
    province_path = PROJECT_ROOT / "data_raw" / "maps" / "新疆维吾尔自治区_省.geojson"
    province = gpd.read_file(province_path)

    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.0))
    cmap_base = {
        "gateway": "Reds",
        "transport": "Blues",
        "commerce": "Greens",
        "processing": "Oranges",
        "resource": "YlOrBr",
        "policy": "Purples",
    }
    for ax, dim in zip(axes.flat, DIMENSION_ORDER):
        gdf.plot(column=dim, cmap=cmap_base[dim], linewidth=0.65, edgecolor="#D5D5D5", legend=False, ax=ax)
        province.boundary.plot(ax=ax, linewidth=1.1, color="#666666")
        top = gdf.nlargest(3, dim)
        offsets = [(0.18, 0.18), (-0.15, 0.12), (0.12, -0.16)]
        for idx, row in enumerate(top.itertuples()):
            c = row.geometry.representative_point()
            dx, dy = offsets[idx]
            label = row.name.replace("自治州", "州").replace("地区", "").replace("市", "")
            ax.text(
                c.x + dx,
                c.y + dy,
                label,
                fontsize=8,
                ha="center",
                va="center",
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.75},
            )
        ax.set_title(DIMENSION_LABELS[dim], fontsize=11, pad=8)
        ax.set_axis_off()
    fig.text(
        0.02,
        0.965,
        "不同开放能力在空间上呈现边境门户、内陆资源与中心枢纽分异",
        ha="left",
        va="top",
        fontsize=15,
        fontweight="bold",
        color="#333333",
    )
    fig.text(
        0.02,
        0.935,
        "六个维度的高值区并不重合，说明新疆开放系统并非单中心扩散，而是多类型节点共同支撑",
        ha="left",
        va="top",
        fontsize=10.5,
        color="#666666",
    )
    fig.subplots_adjust(left=0.03, right=0.98, top=0.86, bottom=0.05, wspace=0.04, hspace=0.12)
    path = FIGURES_DIR / "05_spatial" / "spatial_6dim_maps"
    save_figure(fig, path)
    write_figure_md(
        path,
        "六维空间分异小多图",
        "展示六个开放能力维度在新疆15个地区中的空间分布差异。",
        "不同能力维度的高值区并不重合，说明开放体系的空间支撑具有明显分工。",
        "该图用于把抽象维度结果重新落回到地理空间格局。",
        "正文",
        "原论文空间分异图",
        "是",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
