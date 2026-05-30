from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data_raw"
DATA_PROCESSED = PROJECT_ROOT / "data_processed"
OUTPUTS = PROJECT_ROOT / "outputs"
TABLES = OUTPUTS / "tables"
LOGS = OUTPUTS / "logs"
MODELS = OUTPUTS / "models"
INTERMEDIATE = OUTPUTS / "intermediate"

MISSING_TOKENS = {
    "—",
    "–",
    "-",
    "…",
    "...",
    "NA",
    "N/A",
    "na",
    "n/a",
    "null",
    "NULL",
    "None",
    "",
}

REGION_MAP = {
    "吐鲁番地区": "吐鲁番市",
    "哈密地区": "哈密市",
    "伊犁州直属县(市)": "伊犁哈萨克自治州",
    "伊犁州直属县（市）": "伊犁哈萨克自治州",
    "博州": "博尔塔拉蒙古自治州",
    "巴州": "巴音郭楞蒙古自治州",
    "克州": "克孜勒苏柯尔克孜自治州",
    "昌吉州": "昌吉回族自治州",
}

CANONICAL_REGIONS = [
    "乌鲁木齐市",
    "克拉玛依市",
    "吐鲁番市",
    "哈密市",
    "昌吉回族自治州",
    "博尔塔拉蒙古自治州",
    "巴音郭楞蒙古自治州",
    "阿克苏地区",
    "克孜勒苏柯尔克孜自治州",
    "喀什地区",
    "和田地区",
    "伊犁哈萨克自治州",
    "塔城地区",
    "阿勒泰地区",
    "石河子市",
]

YEARS = list(range(2004, 2024))


@dataclass
class DatasetSpec:
    key: str
    label: str
    file_name: str
    legacy_file: str
    sheet_name: int | str = 0
    raw_features: list[str] = field(default_factory=list)
    keep_features: list[str] = field(default_factory=list)
    derived_features: dict[str, str] = field(default_factory=dict)
    structural_zero_features: set[str] = field(default_factory=set)
    constant_features: set[str] = field(default_factory=set)
    negative_features: set[str] = field(default_factory=set)
    drop_if_missing_streak_ge: int | None = None
    replace_aliases: dict[str, str] = field(default_factory=dict)


DATASET_SPECS: dict[str, DatasetSpec] = {
    "gateway": DatasetSpec(
        key="gateway",
        label="前沿门户接口能力",
        file_name="frontier_gateway.xlsx",
        legacy_file="gateway_legacy.csv",
        sheet_name="Sheet1",
        structural_zero_features={
            "铁路口岸数（个）",
            "航空口岸数（个）",
            "公路口岸数（个）",
            "邻接国家数（个）",
            "总开放口岸数（个）",
            "口岸类型数（类）",
        },
    ),
    "transport": DatasetSpec(
        key="transport",
        label="区域交通集散能力",
        file_name="transport_hub.xlsx",
        legacy_file="transport_legacy.csv",
        raw_features=[
            "第三产业法人单位数（个）",
            "第三产业法人单位数占比（%）",
            "交通运输仓储及邮政业法人单位数（个）",
            "地区生产总值（万元）",
            "第三产业生产总值（万元）",
            "交通运输、仓储和邮政业生产总值（万元）",
            "第三产业生产总值指数（%）",
            "交通运输、仓储和邮政业生产总值指数（%）",
            "各行业平均工资（元）",
            "交通运输仓储和邮政业平均工资（元）",
            "固定资产投资_各行业（万元）",
            "固定资产投资_交通运输、仓储及邮政业（万元）",
            "固定资产投资_信息传输、软件和信息技术服务业（万元）",
            "第三产业增加值（万元）",
            "民用机场数量（个）",
            "是否为自治区商贸物流中心城市（0/1）",
            "是否为自治区重要交通支撑节点（0/1）",
        ],
        keep_features=[
            "交通运输仓储及邮政业法人单位数（个）",
            "交通运输、仓储和邮政业生产总值（万元）",
            "交通运输、仓储和邮政业生产总值指数（%）",
            "民用机场数量（个）",
            "是否为自治区商贸物流中心城市（0/1）",
            "是否为自治区重要交通支撑节点（0/1）",
        ],
        derived_features={
            "服务业比重": "第三产业增加值（万元） / 地区生产总值（万元）",
            "交运仓邮业增加值占地区生产总值比重": "交通运输、仓储和邮政业生产总值（万元） / 地区生产总值（万元）",
            "交运仓邮业增加值占第三产业比重": "交通运输、仓储和邮政业生产总值（万元） / 第三产业增加值（万元）",
            "交运仓邮主体占服务业主体比重": "交通运输仓储及邮政业法人单位数（个） / 第三产业法人单位数（个）",
            "交通工资相对水平": "交通运输仓储和邮政业平均工资（元） / 各行业平均工资（元）",
            "交运仓邮业投资比重": "固定资产投资_交通运输、仓储及邮政业（万元） / 固定资产投资_各行业（万元）",
            "信息支撑强度": "固定资产投资_信息传输、软件和信息技术服务业（万元） / 固定资产投资_交通运输、仓储及邮政业（万元）",
        },
        structural_zero_features={"民用机场数量（个）", "是否为自治区商贸物流中心城市（0/1）", "是否为自治区重要交通支撑节点（0/1）"},
        drop_if_missing_streak_ge=3,
    ),
    "commerce": DatasetSpec(
        key="commerce",
        label="商贸组织服务能力",
        file_name="commerce_service.xlsx",
        legacy_file="commerce_legacy.csv",
        raw_features=[
            "第三产业法人单位数（个）",
            "第三产业法人单位数占比（%）",
            "批发和零售业法人单位数（个）",
            "信息传输计算机服务和软件业法人单位数（个）",
            "住宿和餐饮业法人单位数（个）",
            "金融业法人单位数（个）",
            "地区生产总值（万元）",
            "第三产业生产总值（万元）",
            "第三产业生产总值指数（%）",
            "批发和零售业生产总值（万元）",
            "批发和零售业生产总值指数（%）",
            "各行业平均工资（元）",
            "批发和零售业平均工资（元）",
            "信息传输软件和信息技术服务业平均工资（元）",
            "金融业平均工资（元）",
            "住宿和餐饮业平均工资（元）",
            "租赁和商务服务业平均工资（元）",
            "第三产业增加值（万元）",
            "旅游_旅行社数（个）",
            "旅游_星级宾馆数（个）",
            "固定资产投资_各行业（万元）",
            "固定资产投资_金融业（万元）",
            "固定资产投资_批发和零售业（万元）",
            "固定资产投资_住宿和餐饮业（万元）",
            "固定资产投资_信息传输、软件和信息技术服务业（万元）",
            "固定资产投资_租赁和商务服务业（万元）",
        ],
        keep_features=[
            "批发和零售业法人单位数（个）",
            "信息传输计算机服务和软件业法人单位数（个）",
            "住宿和餐饮业法人单位数（个）",
            "金融业法人单位数（个）",
            "批发和零售业生产总值（万元）",
            "批发和零售业生产总值指数（%）",
            "旅游_旅行社数（个）",
            "旅游_星级宾馆数（个）",
            "第三产业生产总值指数（%）",
        ],
        derived_features={
            "服务业比重（%）": "第三产业增加值（万元） / 地区生产总值（万元）",
            "批零增加值占服务业比重（%）": "批发和零售业生产总值（万元） / 第三产业增加值（万元）",
            "批零增加值占地区经济比重（%）": "批发和零售业生产总值（万元） / 地区生产总值（万元）",
            "批零主体占服务业主体比重（%）": "批发和零售业法人单位数（个） / 第三产业法人单位数（个）",
            "信息软件主体占服务业主体比重（%）": "信息传输计算机服务和软件业法人单位数（个） / 第三产业法人单位数（个）",
            "住宿餐饮主体占服务业主体比重（%）": "住宿和餐饮业法人单位数（个） / 第三产业法人单位数（个）",
            "金融主体占服务业主体比重（%）": "金融业法人单位数（个） / 第三产业法人单位数（个）",
            "批零工资相对水平（%）": "批发和零售业平均工资（元） / 各行业平均工资（元）",
            "信息软件工资相对水平（%）": "信息传输软件和信息技术服务业平均工资（元） / 各行业平均工资（元）",
            "金融业工资相对水平（%）": "金融业平均工资（元） / 各行业平均工资（元）",
            "住宿餐饮工资相对水平（%）": "住宿和餐饮业平均工资（元） / 各行业平均工资（元）",
            "商务服务工资相对水平（%）": "租赁和商务服务业平均工资（元） / 各行业平均工资（元）",
            "金融业投资比重（%）": "固定资产投资_金融业（万元） / 固定资产投资_各行业（万元）",
            "批零业投资比重（%）": "固定资产投资_批发和零售业（万元） / 固定资产投资_各行业（万元）",
            "住宿餐饮投资比重（%）": "固定资产投资_住宿和餐饮业（万元） / 固定资产投资_各行业（万元）",
            "信息软件投资比重（%）": "固定资产投资_信息传输、软件和信息技术服务业（万元） / 固定资产投资_各行业（万元）",
            "商务服务投资比重（%）": "固定资产投资_租赁和商务服务业（万元） / 固定资产投资_各行业（万元）",
        },
        structural_zero_features={"旅游_旅行社数（个）", "旅游_星级宾馆数（个）"},
        drop_if_missing_streak_ge=3,
    ),
    "processing": DatasetSpec(
        key="processing",
        label="产品加工转化能力",
        file_name="processing_conversion.xlsx",
        legacy_file="processing_legacy.csv",
        raw_features=[
            "第二产业法人单位数（个）",
            "第二产业法人单位数占比（%）",
            "地区生产总值（万元）",
            "第二产业增加值（万元）",
            "工业生产总值（万元）",
            "工业生产总值指数（%）",
            "各行业平均工资（元）",
            "制造业平均工资（元）",
            "固定资产投资_各行业（万元）",
            "固定资产投资_制造业（万元）",
            "工业_企业单位数（个）",
            "工业_亏损企业数（个）",
            "工业_总产值（万元）",
            "工业_实收资本（万元）",
            "工业_资产合计（万元）",
            "工业_流动资产合计（万元）",
            "工业_产成品（万元）",
            "工业_固定资产原价（万元）",
            "工业_负债合计（万元）",
            "工业_流动负债（万元）",
            "工业_非流动负债（万元）",
            "工业_所有者权益合计（万元）",
            "工业_营业收入（万元）",
            "工业_营业成本（万元）",
            "工业_营业利润（万元）",
            "工业_亏损企业亏损总额（万元）",
            "工业_利税总额（万元）",
            "工业_本年应交增值税（万元）",
            "工业_全部从业人员年平均人数（人）",
            "工业_销售产值（万元）",
            "工业_出口交货值（万元）",
            "工业效益_产值利税率（%）",
            "工业效益_总资产贡献率（%）",
            "工业效益_资本保值增值率（%）",
            "工业效益_资产负债率（%）",
            "工业效益_流动资产周转次数（次/年）",
            "工业效益_成本费用利润率（%）",
            "工业效益_全员劳动生产率（万元/人）",
            "工业_利润总额（万元）",
        ],
        keep_features=[
            "工业生产总值（万元）",
            "工业生产总值指数（%）",
            "固定资产投资_制造业（万元）",
            "工业_企业单位数（个）",
            "制造业平均工资（元）",
            "工业效益_产值利税率（%）",
            "工业效益_总资产贡献率（%）",
            "工业效益_资本保值增值率（%）",
            "工业效益_资产负债率（%）",
            "工业效益_流动资产周转次数（次/年）",
            "工业效益_成本费用利润率（%）",
            "工业效益_全员劳动生产率（万元/人）",
        ],
        derived_features={
            "第二产业比重（%）": "第二产业增加值（万元） / 地区生产总值（万元）",
            "工业化水平（%）": "工业生产总值（万元） / 地区生产总值（万元）",
            "制造业投资比重（%）": "固定资产投资_制造业（万元） / 固定资产投资_各行业（万元）",
            "工业主体占第二产业主体比重（%）": "工业_企业单位数（个） / 第二产业法人单位数（个）",
            "工业销售率": "工业_销售产值（万元） / 工业_总产值（万元）",
            "工业外向度（%）": "工业_出口交货值（万元） / 工业_销售产值（万元）",
            "亏损企业占比（%）": "工业_亏损企业数（个） / 工业_企业单位数（个）",
            "人均资本占有（万元/人）": "工业_实收资本（万元） / 工业_全部从业人员年平均人数（人）",
            "人均资产规模（万元/人）": "工业_资产合计（万元） / 工业_全部从业人员年平均人数（人）",
            "固定资产装备水平（万元/人）": "工业_固定资产原价（万元） / 工业_全部从业人员年平均人数（人）",
            "库存产出比（%）": "工业_产成品（万元） / 工业_营业收入（万元）",
            "流动负债比重（%）": "工业_流动负债（万元） / 工业_负债合计（万元）",
            "非流动负债比重（%）": "工业_非流动负债（万元） / 工业_负债合计（万元）",
            "资本稳定性（%）": "工业_所有者权益合计（万元） / 工业_资产合计（万元）",
            "营业成本率（%）": "工业_营业成本（万元） / 工业_营业收入（万元）",
            "利润率（%）": "工业_营业利润（万元） / 工业_营业收入（万元）",
            "税负率（%）": "工业_本年应交增值税（万元） / 工业_营业收入（万元）",
            "亏损压力（%）": "工业_亏损企业亏损总额（万元） / 工业_营业收入（万元）",
            "利税实现率（%）": "工业_利税总额（万元） / 工业_营业收入（万元）",
            "利润总额率（%）": "工业_利润总额（万元） / 工业_营业收入（万元）",
        },
        negative_features={"工业效益_资产负债率（%）", "亏损企业占比（%）", "库存产出比（%）", "流动负债比重（%）", "非流动负债比重（%）", "营业成本率（%）", "税负率（%）", "亏损压力（%）"},
        drop_if_missing_streak_ge=3,
    ),
    "resource": DatasetSpec(
        key="resource",
        label="资源能源供给能力",
        file_name="resource_energy.xlsx",
        legacy_file="resource_legacy.csv",
        keep_features=[
            "第一产业生产总值指数（%）",
            "第一产业法人单位数占比（%）",
            "土地面积（平方公里）",
            "工业产品_原煤（万吨）",
            "工业产品_原油（万吨）",
            "工业产品_天然气（万立方米）",
            "工业产品_发电量（亿千瓦时）",
            "工业产品_水电（亿千瓦时）",
            "粮食作物（吨）",
            "棉花（吨）",
            "油料（吨）",
            "蔬菜（吨）",
            "果用瓜（吨）",
            "甜瓜（吨）",
            "苜蓿（吨）",
            "工业产品_原盐（万吨）",
            "工业产品_水泥（万吨）",
            "工业产品_烧碱（吨）",
            "工业产品_合成氨（吨，折纯）",
            "工业产品_农用氮磷钾化肥（吨）",
            "工业产品_碳化钙（电石，吨）",
            "工业产品_钢材（万吨）",
            "工业产品_塑料制品（吨）",
            "工业产品_纱（吨）",
            "工业产品_布（万米）",
        ],
        derived_features={
            "第一产业比重": "第一产业增加值（万元） / 地区生产总值（万元）",
            "农林牧渔投资比重": "固定资产投资_农、林、牧、渔业（万元） / 固定资产投资_各行业（万元）",
            "采矿业投资比重": "固定资产投资_采矿业（万元） / 固定资产投资_各行业（万元）",
            "电热燃水投资比重": "固定资产投资_电力、热力、燃气及水生产和供应业（万元） / 固定资产投资_各行业（万元）",
            "农林牧渔工资相对水平": "农林牧渔业平均工资（元） / 各行业平均工资（元）",
            "采矿业工资相对水平": "采矿业平均工资（元） / 各行业平均工资（元）",
            "电热燃水工资相对水平": "电力热力燃气及水生产和供应业平均工资（元） / 各行业平均工资（元）",
            "长绒棉特色度": "长绒棉（吨） / 棉花（吨）",
            "清洁电力比重": "工业产品_水电（亿千瓦时） / 工业产品_发电量（亿千瓦时）",
        },
        structural_zero_features={
            "工业产品_原煤（万吨）",
            "工业产品_原油（万吨）",
            "工业产品_天然气（万立方米）",
            "棉花（吨）",
            "苜蓿（吨）",
            "长绒棉（吨）",
            "工业产品_原盐（万吨）",
            "工业产品_水泥（万吨）",
            "工业产品_烧碱（吨）",
            "工业产品_合成氨（吨，折纯）",
            "工业产品_农用氮磷钾化肥（吨）",
            "工业产品_碳化钙（电石，吨）",
            "工业产品_钢材（万吨）",
            "工业产品_塑料制品（吨）",
            "工业产品_纱（吨）",
            "工业产品_布（万米）",
            "果用瓜（吨）",
            "甜瓜（吨）",
        },
        constant_features={"土地面积（平方公里）"},
        replace_aliases={"果用瓜（吨）": "果用瓜（吨）", "甜瓜（吨）": "甜瓜（吨）"},
    ),
    "policy": DatasetSpec(
        key="policy",
        label="政策平台赋能能力",
        file_name="policy_platform.xlsx",
        legacy_file="policy_legacy.csv",
        sheet_name="Sheet1",
        structural_zero_features={
            "是否为综合保税区/保税物流中心（0/1）",
            "是否为跨境电商综合试验区（0/1）",
            "是否进入国家或自治区重点开放平台名录（0/1）",
            "是否为国家物流枢纽承载城市（0/1）",
            "政策平台总量（个）",
            "政策积累存量（年）",
        },
    ),
}

RESOURCE_STAGE_GROUPS = {
    "energy_supply": [
        "工业产品_原煤（万吨）",
        "工业产品_原油（万吨）",
        "工业产品_天然气（万立方米）",
        "工业产品_发电量（亿千瓦时）",
        "工业产品_水电（亿千瓦时）",
        "清洁电力比重",
        "采矿业投资比重",
        "电热燃水投资比重",
        "采矿业工资相对水平",
        "电热燃水工资相对水平",
    ],
    "agri_supply": [
        "粮食作物（吨）",
        "棉花（吨）",
        "油料（吨）",
        "蔬菜（吨）",
        "果用瓜（吨）",
        "甜瓜（吨）",
        "苜蓿（吨）",
        "第一产业生产总值指数（%）",
        "第一产业法人单位数占比（%）",
        "第一产业比重",
        "农林牧渔投资比重",
        "农林牧渔工资相对水平",
        "长绒棉特色度",
        "土地面积（平方公里）",
    ],
    "material_supply": [
        "工业产品_原盐（万吨）",
        "工业产品_水泥（万吨）",
        "工业产品_烧碱（吨）",
        "工业产品_合成氨（吨，折纯）",
        "工业产品_农用氮磷钾化肥（吨）",
        "工业产品_碳化钙（电石，吨）",
        "工业产品_钢材（万吨）",
        "工业产品_塑料制品（吨）",
        "工业产品_纱（吨）",
        "工业产品_布（万米）",
    ],
}

ABILITY_SCORE_FILES = {
    "entropy_yearly": "ability_scores_entropy_yearly.csv",
    "entropy_global": "ability_scores_entropy_global.csv",
    "critic": "ability_scores_critic.csv",
    "cv": "ability_scores_cv.csv",
    "equal": "ability_scores_equal.csv",
    "pca": "ability_scores_pca.csv",
}

BORDER_REGIONS = {
    "伊犁哈萨克自治州",
    "博尔塔拉蒙古自治州",
    "塔城地区",
    "阿勒泰地区",
    "克孜勒苏柯尔克孜自治州",
    "喀什地区",
    "和田地区",
    "阿克苏地区",
    "巴音郭楞蒙古自治州",
    "哈密市",
}

NORTHERN_XJ = {
    "乌鲁木齐市",
    "克拉玛依市",
    "石河子市",
    "昌吉回族自治州",
    "博尔塔拉蒙古自治州",
    "伊犁哈萨克自治州",
    "塔城地区",
    "阿勒泰地区",
    "吐鲁番市",
    "哈密市",
}


def ensure_dirs() -> None:
    for path in [DATA_PROCESSED, TABLES, LOGS, MODELS, INTERMEDIATE]:
        path.mkdir(parents=True, exist_ok=True)


def get_logger(log_name: str) -> logging.Logger:
    ensure_dirs()
    logger = logging.getLogger(log_name)
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    file_handler = logging.FileHandler(LOGS / log_name, encoding="utf-8")
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)
    logger.addHandler(logging.StreamHandler())
    return logger


def standardize_region(value: Any) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    return REGION_MAP.get(text, text)


def normalize_header(df: pd.DataFrame, city_col: str = "地区名称", year_col: str = "年份") -> pd.DataFrame:
    if city_col in df.columns and year_col in df.columns:
        return df
    for i in range(min(8, len(df))):
        row = ["" if pd.isna(x) else str(x).strip() for x in df.iloc[i].tolist()]
        if city_col in row and year_col in row:
            data = df.iloc[i + 1 :].copy()
            data.columns = row
            return data.loc[:, [c for c in data.columns if str(c).strip()]]
    return df


def normalize_columns(df: pd.DataFrame, aliases: dict[str, str] | None = None) -> pd.DataFrame:
    aliases = aliases or {}
    cols = []
    for col in df.columns:
        text = "" if pd.isna(col) else str(col).strip().replace("(", "（").replace(")", "）")
        cols.append(aliases.get(text, text))
    df = df.copy()
    df.columns = cols
    return df.loc[:, [c for c in df.columns if str(c).strip()]]


def replace_missing_tokens(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace(list(MISSING_TOKENS), np.nan)


def safe_divide(a: pd.Series, b: pd.Series) -> pd.Series:
    return a / b.replace(0, np.nan)


def eval_formula(df: pd.DataFrame, formula: str) -> pd.Series:
    if " / " in formula:
        left, right = formula.split(" / ", 1)
        return safe_divide(df[left], df[right])
    if " + " in formula:
        parts = formula.split(" + ")
        result = pd.Series(0.0, index=df.index)
        for part in parts:
            result = result.add(df[part], fill_value=np.nan)
        return result
    return df[formula]


def read_excel_first_sheet(path: Path, sheet_name: int | str = 0) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name, dtype=object)
    return replace_missing_tokens(normalize_columns(normalize_header(df)))


def read_legacy_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=object)
    df = replace_missing_tokens(normalize_columns(df))
    if "地区名称" in df.columns:
        df["地区名称"] = df["地区名称"].map(standardize_region)
    if "年份" in df.columns:
        df["年份"] = pd.to_numeric(df["年份"], errors="coerce")
    for col in df.columns:
        if col not in {"地区名称", "年份"}:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def build_complete_panel() -> pd.DataFrame:
    return pd.MultiIndex.from_product([CANONICAL_REGIONS, YEARS], names=["地区名称", "年份"]).to_frame(index=False)


def max_missing_streak(series: pd.Series) -> int:
    best = 0
    cur = 0
    for flag in series.isna():
        if flag:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def classify_outliers(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    clean = pd.to_numeric(series, errors="coerce")
    q1 = clean.quantile(0.25)
    q3 = clean.quantile(0.75)
    iqr = q3 - q1
    if pd.isna(iqr) or iqr == 0:
        iqr_mask = pd.Series(False, index=series.index)
    else:
        iqr_mask = (clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)
    z = pd.Series(stats.zscore(clean, nan_policy="omit"), index=series.index)
    z_mask = z.abs() > 3 if z.notna().any() else pd.Series(False, index=series.index)
    return iqr_mask.fillna(False), z_mask.fillna(False)


def suspicious_unit_mask(df: pd.DataFrame, value_col: str) -> pd.Series:
    ordered = df.sort_values(["地区名称", "年份"]).copy()
    ratio = ordered.groupby("地区名称")[value_col].transform(
        lambda s: (s / s.shift(1).replace(0, np.nan)).abs()
    )
    return ratio > 10


def zscore_standardize(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce")
    mean = vals.mean()
    std = vals.std(ddof=0)
    if pd.isna(std) or std == 0:
        return pd.Series(0.0, index=series.index)
    return (vals - mean) / std


def minmax_oriented(df: pd.DataFrame, negative_features: set[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        lo = s.min()
        hi = s.max()
        if pd.isna(lo) or pd.isna(hi) or math.isclose(lo, hi):
            out[col] = 0.0
        elif col in negative_features:
            out[col] = (hi - s) / (hi - lo)
        else:
            out[col] = (s - lo) / (hi - lo)
    return out.fillna(0.0)


def entropy_weights(df: pd.DataFrame) -> pd.Series:
    x = df.clip(lower=0).copy()
    n_rows = len(x)
    if x.shape[1] == 0:
        return pd.Series(dtype=float)
    if n_rows <= 1:
        return pd.Series(1 / x.shape[1], index=x.columns)
    p = x.div(x.sum(axis=0).replace(0, np.nan), axis=1).fillna(1 / n_rows)
    k = 1 / np.log(n_rows)
    e = -k * (p * np.log(np.where(p > 0, p, 1))).sum(axis=0)
    d = 1 - e
    if math.isclose(float(d.sum()), 0.0):
        return pd.Series(1 / x.shape[1], index=x.columns)
    return d / d.sum()


def critic_weights(df: pd.DataFrame) -> pd.Series:
    if df.shape[1] == 0:
        return pd.Series(dtype=float)
    std = df.std(ddof=0)
    corr = df.corr().fillna(0.0)
    conflict = (1 - corr).sum(axis=0)
    c = std * conflict
    if math.isclose(float(c.sum()), 0.0):
        return pd.Series(1 / df.shape[1], index=df.columns)
    return c / c.sum()


def cv_weights(df: pd.DataFrame) -> pd.Series:
    mean = df.mean().replace(0, np.nan).abs()
    cv = (df.std(ddof=0) / mean).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    if math.isclose(float(cv.sum()), 0.0):
        return pd.Series(1 / df.shape[1], index=df.columns)
    return cv / cv.sum()


def equal_weights(columns: list[str]) -> pd.Series:
    if not columns:
        return pd.Series(dtype=float)
    return pd.Series(1 / len(columns), index=columns)


def pca_weights(df: pd.DataFrame) -> pd.Series:
    if df.shape[1] == 0:
        return pd.Series(dtype=float)
    x = zscore_standardize(df).fillna(0.0) if isinstance(df, pd.Series) else df.apply(zscore_standardize)
    n_components = min(df.shape[0], df.shape[1])
    if n_components == 0:
        return pd.Series(dtype=float)
    pca = PCA(n_components=n_components, random_state=0)
    pca.fit(x)
    load = np.abs(pca.components_.T) @ pca.explained_variance_ratio_
    if np.isclose(load.sum(), 0):
        return pd.Series(1 / df.shape[1], index=df.columns)
    return pd.Series(load / load.sum(), index=df.columns)


def score_from_weights(df: pd.DataFrame, weights: pd.Series) -> pd.Series:
    weights = weights.reindex(df.columns).fillna(0.0)
    return df.mul(weights, axis=1).sum(axis=1)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_trade_panel() -> pd.DataFrame:
    trade = pd.read_excel(DATA_RAW / "trade_support_source.xlsx")
    gdp = pd.read_excel(DATA_RAW / "gdp_population_cpi.xlsx")
    trade = trade.rename(columns={"地区": "region", "年份": "year"})
    gdp = gdp.rename(columns={"地区": "region", "年份": "year"})
    trade["region"] = trade["region"].map(standardize_region)
    gdp["region"] = gdp["region"].map(standardize_region)
    trade["year"] = pd.to_numeric(trade["year"], errors="coerce").astype(int)
    gdp["year"] = pd.to_numeric(gdp["year"], errors="coerce").astype(int)
    merged = trade.merge(gdp, on=["region", "year"], how="left")
    merged["trade_total"] = pd.to_numeric(merged["对外经贸_进出口贸易_进出口总额_万美元"], errors="coerce")
    merged["export"] = pd.to_numeric(merged["对外经贸_进出口贸易_出口额_万美元"], errors="coerce")
    merged["import"] = pd.to_numeric(merged["对外经贸_进出口贸易_进口额_万美元"], errors="coerce")
    merged["gdp"] = pd.to_numeric(merged["地区生产总值_万元"], errors="coerce")
    merged["secondary_gdp"] = pd.to_numeric(merged.get("第二产业增加值_万元"), errors="coerce")
    merged["policy_platform_proxy"] = pd.to_numeric(merged.get("备注"), errors="coerce")
    merged["ln_trade_total"] = np.log1p(merged["trade_total"])
    merged["ln_export"] = np.log1p(merged["export"])
    merged["ln_import"] = np.log1p(merged["import"])
    merged["ln_gdp"] = np.log1p(merged["gdp"])
    merged["covid"] = (merged["year"] >= 2020).astype(int)
    merged["bri"] = (merged["year"] >= 2013).astype(int)
    merged["border_group"] = np.where(merged["region"].isin(BORDER_REGIONS), "border", "inland")
    merged["north_south_group"] = np.where(merged["region"].isin(NORTHERN_XJ), "north", "south")
    return merged


def load_ability_scores(method: str) -> pd.DataFrame:
    df = pd.read_csv(TABLES / ABILITY_SCORE_FILES[method])
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype(int)
    return df


def load_adjacency_matrix() -> pd.DataFrame:
    adj = pd.read_csv(DATA_RAW / "adjacency_matrix_15x15.csv", index_col=0)
    adj.index = [standardize_region(x) for x in adj.index]
    adj.columns = [standardize_region(x) for x in adj.columns]
    adj = adj.reindex(index=CANONICAL_REGIONS, columns=CANONICAL_REGIONS).fillna(0.0)
    return adj.astype(float)
