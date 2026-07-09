#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
黄金彩虹图（Gold Rainbow Chart）

核心逻辑
--------
1. 现代月度金价：DataHub / World Bank Pink Sheet，美元/金衡盎司。
2. 1971 年体系解体前：
   - auto 模式优先尝试 MeasuringWorth 的 London market price；
   - 1968-04 后保留自由市场月度价格（两级黄金市场已形成）；
   - 可用 --pre1971-csv 注入二级市场、暗示价、租赁市场换算价，并覆盖公开序列。
3. 在对数价格空间拟合长期时间趋势：
      ln(P_t) = b0 + b1 ln(t) [+ b2 ln(t)^2]
   默认使用 Huber IRLS 稳健回归，避免少数尖峰支配趋势。
4. 用稳健残差尺度（MAD）构造 9 个等宽对数彩虹带。

本图只是一种长期相对估值可视化，不构成投资建议。跨货币制度的单一趋势
曲线具有强模型假设，建议同时比较不同 fit_start 和 real-price 设定。

示例
----
python gold_rainbow_chart.py
python gold_rainbow_chart.py --start 1919-01-01 --forecast-years 10
python gold_rainbow_chart.py --real
python gold_rainbow_chart.py --pre1971-csv pre1971_market_proxy.csv
python gold_rainbow_chart.py --fit-start 1968-04-01 --model power
"""

from __future__ import annotations

import argparse
import io
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


DATAHUB_GOLD_URL = (
    "https://datahub.io/core/gold-prices/_r/-/data/monthly-processed.csv"
)
FRED_CPI_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCNS"
MEASURINGWORTH_URL = (
    "https://www.measuringworth.com/datasets/gold/result.php"
    "?london=on&year_result={end_year}&year_source={start_year}"
)
DEFAULT_REGIME_DATE = pd.Timestamp("1971-08-15")
FREE_MARKET_START = pd.Timestamp("1968-04-01")


BAND_LABELS = [
    "深度低估",
    "显著低估",
    "低估",
    "偏低",
    "合理区间",
    "偏高",
    "高估",
    "显著高估",
    "泡沫区",
]

# 从冷色到暖色；可按个人审美替换。
BAND_COLORS = [
    "#2447A6",
    "#2774C8",
    "#2AA7C9",
    "#36B37E",
    "#A5C93A",
    "#F2D33D",
    "#F39C34",
    "#E85B3F",
    "#B71C2B",
]


@dataclass
class FitResult:
    beta: np.ndarray
    degree: int
    sigma: float
    r2_log: float
    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    origin: pd.Timestamp


class DataError(RuntimeError):
    pass


def build_http_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=4,
        connect=4,
        read=4,
        backoff_factor=0.8,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/124 Safari/537.36"
            )
        }
    )
    return session


def read_csv_from_url(url: str, session: requests.Session) -> pd.DataFrame:
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return pd.read_csv(io.BytesIO(response.content))


def normalize_gold_frame(raw: pd.DataFrame, source_name: str) -> pd.DataFrame:
    date_candidates = ["Date", "date", "DATE", "Month", "month"]
    price_candidates = [
        "PriceUSD",
        "price_usd",
        "Price",
        "price",
        "Close",
        "close",
        "Value",
        "value",
    ]

    date_col = next((c for c in date_candidates if c in raw.columns), None)
    price_col = next((c for c in price_candidates if c in raw.columns), None)
    if date_col is None or price_col is None:
        raise DataError(
            "CSV 至少需要日期列 Date/date 和价格列 PriceUSD/Price/Close。"
        )

    out = pd.DataFrame(
        {
            "Date": pd.to_datetime(raw[date_col], errors="coerce"),
            "Price": pd.to_numeric(
                raw[price_col].astype(str).str.replace(",", "", regex=False),
                errors="coerce",
            ),
        }
    )
    out = out.dropna().query("Price > 0").copy()
    out["Date"] = out["Date"].dt.to_period("M").dt.to_timestamp()
    out = out.groupby("Date", as_index=False)["Price"].mean()
    out["Source"] = source_name
    return out.sort_values("Date").reset_index(drop=True)


def expand_annual_to_monthly(annual: pd.DataFrame, source_name: str) -> pd.DataFrame:
    rows: list[dict] = []
    for item in annual.itertuples(index=False):
        year = int(item.Year)
        price = float(item.Price)
        for month in range(1, 13):
            rows.append(
                {
                    "Date": pd.Timestamp(year=year, month=month, day=1),
                    "Price": price,
                    "Source": source_name,
                }
            )
    return pd.DataFrame(rows)


def load_base_gold(
    session: requests.Session, local_csv: str | None = None
) -> pd.DataFrame:
    if local_csv:
        raw = pd.read_csv(local_csv)
        source = f"本地月度序列: {Path(local_csv).name}"
    else:
        raw = read_csv_from_url(DATAHUB_GOLD_URL, session)
        source = "DataHub / World Bank Pink Sheet"
    return normalize_gold_frame(raw, source)


def fetch_measuringworth_london(
    session: requests.Session, start_year: int, end_year: int = 1967
) -> pd.DataFrame:
    """抓取年度 London market price，而非美国官方法定平价。"""
    url = MEASURINGWORTH_URL.format(
        start_year=max(1718, start_year), end_year=max(end_year, start_year)
    )
    response = session.get(url, timeout=30)
    response.raise_for_status()
    text = BeautifulSoup(response.text, "html.parser").get_text(" ", strip=True)

    # 页面通常显示成“1967 $ 35.19”或“1967$ 35.19”。
    pattern = re.compile(
        r"(?<!\d)((?:17|18|19|20)\d{2})\s*\$\s*"
        r"([0-9][0-9,]*(?:\.\d+)?)"
    )
    values: dict[int, float] = {}
    for year_str, price_str in pattern.findall(text):
        year = int(year_str)
        if start_year <= year <= end_year:
            values[year] = float(price_str.replace(",", ""))

    if len(values) < max(5, min(20, end_year - start_year + 1)):
        raise DataError(
            "未能从 MeasuringWorth 解析到足够的 London market price。"
        )

    annual = pd.DataFrame(
        {"Year": sorted(values), "Price": [values[y] for y in sorted(values)]}
    )
    return expand_annual_to_monthly(
        annual, "MeasuringWorth London market price（年度均价展开）"
    )


def load_custom_pre1971_proxy(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path)
    frame = normalize_gold_frame(raw, f"自定义市场代理价: {Path(path).name}")

    # 若每年只有一个观测值，则视为年度均值，诚实地重复到该年的 12 个月；
    # 不做平滑插值，以免制造不存在的月度波动。
    counts = frame.assign(Year=frame["Date"].dt.year).groupby("Year").size()
    if len(counts) >= 2 and counts.median() <= 1:
        annual = frame.assign(Year=frame["Date"].dt.year).groupby(
            "Year", as_index=False
        )["Price"].mean()
        return expand_annual_to_monthly(
            annual, f"自定义市场代理价: {Path(path).name}（年度展开）"
        )
    return frame


def merge_pre1971_proxy(
    base: pd.DataFrame,
    session: requests.Session,
    start_year: int,
    mode: str,
    custom_csv: str | None,
    verbose: bool = True,
) -> pd.DataFrame:
    result = base.copy().set_index("Date")
    proxy: pd.DataFrame | None = None

    if custom_csv:
        proxy = load_custom_pre1971_proxy(custom_csv)
        # 自定义代理价只覆盖 1971-08 之前已有的对应月份。
        proxy = proxy[proxy["Date"] < DEFAULT_REGIME_DATE.replace(day=1)]
    elif mode in {"auto", "measuringworth"}:
        try:
            proxy = fetch_measuringworth_london(
                session=session,
                start_year=start_year,
                end_year=FREE_MARKET_START.year - 1,
            )
            if verbose:
                print("[数据] 已载入 MeasuringWorth London market price。")
        except Exception as exc:
            if mode == "measuringworth":
                raise
            if verbose:
                print(
                    "[警告] London market price 获取失败，回退到公开基础序列："
                    f"{exc}",
                    file=sys.stderr,
                )

    if proxy is not None and not proxy.empty:
        proxy = proxy.set_index("Date")
        common = result.index.intersection(proxy.index)
        result.loc[common, ["Price", "Source"]] = proxy.loc[
            common, ["Price", "Source"]
        ]

        # 自定义 CSV 可能包含基础序列没有的月份。
        extra = proxy.loc[~proxy.index.isin(result.index)]
        if not extra.empty:
            result = pd.concat([result, extra], axis=0)

    return result.reset_index().sort_values("Date").reset_index(drop=True)


def load_cpi(session: requests.Session, local_csv: str | None = None) -> pd.DataFrame:
    if local_csv:
        raw = pd.read_csv(local_csv)
    else:
        raw = read_csv_from_url(FRED_CPI_URL, session)

    date_col = "DATE" if "DATE" in raw.columns else raw.columns[0]
    value_candidates = [c for c in raw.columns if c != date_col]
    if not value_candidates:
        raise DataError("CPI CSV 中没有数值列。")
    value_col = value_candidates[0]

    cpi = pd.DataFrame(
        {
            "Date": pd.to_datetime(raw[date_col], errors="coerce"),
            "CPI": pd.to_numeric(raw[value_col], errors="coerce"),
        }
    ).dropna()
    cpi["Date"] = cpi["Date"].dt.to_period("M").dt.to_timestamp()
    return cpi.groupby("Date", as_index=False)["CPI"].mean()


def to_real_price(gold: pd.DataFrame, cpi: pd.DataFrame) -> pd.DataFrame:
    out = gold.merge(cpi, on="Date", how="left").sort_values("Date")
    out["CPI"] = out["CPI"].interpolate(method="linear").ffill().bfill()
    if out["CPI"].isna().any():
        raise DataError("CPI 无法覆盖所选金价区间。")
    base_cpi = float(out["CPI"].dropna().iloc[-1])
    out["NominalPrice"] = out["Price"]
    out["Price"] = out["Price"] * base_cpi / out["CPI"]
    return out


def elapsed_years(dates: Iterable[pd.Timestamp], origin: pd.Timestamp) -> np.ndarray:
    date_index = pd.DatetimeIndex(dates)
    return ((date_index - origin).days / 365.2425 + 1.0).to_numpy(dtype=float)


def design_matrix(t_years: np.ndarray, degree: int) -> np.ndarray:
    if np.any(t_years <= 0):
        raise ValueError("时间变量必须大于 0。")
    x = np.log(t_years)
    return np.column_stack([x**i for i in range(degree + 1)])


def huber_irls(
    X: np.ndarray,
    y: np.ndarray,
    c: float = 1.345,
    max_iter: int = 100,
    tol: float = 1e-10,
) -> np.ndarray:
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(max_iter):
        residual = y - X @ beta
        median = np.median(residual)
        scale = 1.4826 * np.median(np.abs(residual - median)) + 1e-12
        u = residual / scale
        weights = np.ones_like(u)
        mask = np.abs(u) > c
        weights[mask] = c / np.abs(u[mask])

        sqrt_w = np.sqrt(weights)
        beta_new = np.linalg.lstsq(
            X * sqrt_w[:, None], y * sqrt_w, rcond=None
        )[0]
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            break
        beta = beta_new
    return beta


def fit_trend(
    data: pd.DataFrame,
    origin: pd.Timestamp,
    fit_start: pd.Timestamp,
    fit_end: pd.Timestamp | None,
    degree: int,
) -> FitResult:
    mask = data["Date"] >= fit_start
    if fit_end is not None:
        mask &= data["Date"] <= fit_end
    sample = data.loc[mask].dropna(subset=["Price"]).copy()
    if len(sample) < 36:
        raise DataError("拟合样本少于 36 个月，请扩大 fit_start/fit_end 区间。")

    t = elapsed_years(sample["Date"], origin)
    X = design_matrix(t, degree)
    y = np.log(sample["Price"].to_numpy(dtype=float))
    beta = huber_irls(X, y)
    fitted = X @ beta
    residual = y - fitted

    median = float(np.median(residual))
    sigma = float(1.4826 * np.median(np.abs(residual - median)))
    if not np.isfinite(sigma) or sigma <= 1e-8:
        sigma = float(np.std(residual, ddof=max(1, degree + 1)))
    if not np.isfinite(sigma) or sigma <= 1e-8:
        raise DataError("残差尺度接近 0，无法构造彩虹带。")

    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return FitResult(
        beta=beta,
        degree=degree,
        sigma=sigma,
        r2_log=r2,
        fit_start=sample["Date"].min(),
        fit_end=sample["Date"].max(),
        origin=origin,
    )


def predict_log_trend(
    dates: Iterable[pd.Timestamp], origin: pd.Timestamp, fit: FitResult
) -> np.ndarray:
    t = elapsed_years(dates, origin)
    return design_matrix(t, fit.degree) @ fit.beta


def choose_chinese_font() -> str | None:
    preferred = [
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "SimHei",
        "PingFang SC",
        "WenQuanYi Micro Hei",
    ]
    installed = {font.name for font in font_manager.fontManager.ttflist}
    return next((name for name in preferred if name in installed), None)


def band_index(z_score: float, edges: np.ndarray) -> int:
    return int(np.clip(np.searchsorted(edges, z_score, side="right") - 1, 0, 8))


def plot_rainbow(
    data: pd.DataFrame,
    fit: FitResult,
    output: str,
    forecast_years: int,
    title: str,
    real_price: bool,
    show: bool,
    regime_line: bool,
) -> pd.DataFrame:
    model_origin = fit.origin
    timeline_start = data["Date"].min()
    last_date = data["Date"].max()
    end_date = last_date + pd.DateOffset(years=forecast_years)
    timeline = pd.date_range(timeline_start, end_date, freq="MS")

    log_center = predict_log_trend(timeline, model_origin, fit)
    center = np.exp(log_center)

    # 9 个彩虹区间需要 10 条边界。每个相邻边界在对数空间等距。
    z_edges = np.linspace(-2.7, 2.7, 10)
    boundaries = np.exp(log_center[:, None] + fit.sigma * z_edges[None, :])

    font = choose_chinese_font()
    if font:
        plt.rcParams["font.sans-serif"] = [font]
    plt.rcParams["axes.unicode_minus"] = False

    fig, ax = plt.subplots(figsize=(17, 9.5), dpi=150)
    ax.set_facecolor("#FAFAF7")
    fig.patch.set_facecolor("white")

    for i, (label, color) in enumerate(zip(BAND_LABELS, BAND_COLORS)):
        ax.fill_between(
            timeline,
            boundaries[:, i],
            boundaries[:, i + 1],
            color=color,
            alpha=0.82,
            linewidth=0,
            zorder=1,
        )

    ax.plot(
        timeline,
        center,
        color="#202020",
        linestyle="--",
        linewidth=1.3,
        alpha=0.85,
        label="稳健长期趋势中枢",
        zorder=3,
    )
    ax.plot(
        data["Date"],
        data["Price"],
        color="#111111",
        linewidth=1.45,
        label="黄金月度价格",
        zorder=4,
    )

    if regime_line:
        ax.axvline(
            DEFAULT_REGIME_DATE,
            color="#222222",
            linestyle=":",
            linewidth=1.2,
            alpha=0.9,
            zorder=5,
        )
        y_for_text = boundaries[
            np.argmin(np.abs(timeline - DEFAULT_REGIME_DATE)), 8
        ]
        ax.text(
            DEFAULT_REGIME_DATE,
            y_for_text,
            "  1971-08-15\n  布雷顿森林体系终止美元兑金兑换",
            va="top",
            ha="left",
            fontsize=9,
            color="#202020",
            zorder=6,
        )

    latest = data.iloc[-1]
    latest_log_center = float(
        predict_log_trend([latest["Date"]], model_origin, fit)[0]
    )
    latest_center = math.exp(latest_log_center)
    latest_z = (math.log(float(latest["Price"])) - latest_log_center) / fit.sigma
    idx = band_index(latest_z, z_edges)

    ax.scatter(
        [latest["Date"]],
        [latest["Price"]],
        s=55,
        color="white",
        edgecolor="#111111",
        linewidth=1.5,
        zorder=7,
    )
    ax.annotate(
        (
            f"{latest['Date']:%Y-%m}\n"
            f"${latest['Price']:,.0f}/oz\n"
            f"{BAND_LABELS[idx]}\n"
            f"相对中枢 {latest['Price'] / latest_center:.2f}×"
        ),
        xy=(latest["Date"], latest["Price"]),
        xytext=(18, 20),
        textcoords="offset points",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.45", fc="white", ec="#333333", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#333333"),
        zorder=8,
    )

    ax.set_yscale("log")
    all_positive = boundaries[boundaries > 0]
    y_min = max(float(np.nanmin(all_positive)) * 0.85, 0.01)
    y_max = float(np.nanmax(all_positive)) * 1.15
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(timeline.min(), timeline.max())

    ax.xaxis.set_major_locator(mdates.YearLocator(base=10))
    ax.xaxis.set_minor_locator(mdates.YearLocator(base=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.55, alpha=0.38)
    ax.grid(True, which="minor", axis="x", linestyle=":", linewidth=0.35, alpha=0.2)

    price_kind = "按最新CPI折算的实际美元" if real_price else "名义美元"
    model_name = "二次弯曲幂律" if fit.degree == 2 else "幂律"
    ax.set_title(title, fontsize=20, pad=18, fontweight="bold")
    ax.set_ylabel(f"黄金价格（{price_kind}/金衡盎司，对数刻度）", fontsize=12)
    ax.set_xlabel("日期", fontsize=12)

    subtitle = (
        f"{model_name}稳健回归；拟合区间 {fit.fit_start:%Y-%m}—{fit.fit_end:%Y-%m}；"
        f"log-price R²={fit.r2_log:.3f}；彩虹带宽基于 MAD 稳健残差"
    )
    ax.text(
        0.5,
        1.005,
        subtitle,
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=10,
        color="#444444",
    )

    legend_handles = [
        Patch(facecolor=color, edgecolor="none", label=label)
        for label, color in zip(BAND_LABELS, BAND_COLORS)
    ]
    legend_handles += [
        plt.Line2D([0], [0], color="#111111", lw=1.5, label="黄金月度价格"),
        plt.Line2D(
            [0], [0], color="#202020", lw=1.3, ls="--", label="长期趋势中枢"
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        ncol=2,
        fontsize=8.5,
        frameon=True,
        framealpha=0.92,
    )

    source_summary = "；".join(data["Source"].dropna().astype(str).unique())
    fig.text(
        0.01,
        0.012,
        "数据源：" + source_summary,
        ha="left",
        va="bottom",
        fontsize=7.8,
        color="#555555",
    )
    fig.text(
        0.99,
        0.012,
        "1971年前代理价存在制度性与口径不确定性；本图不构成投资建议",
        ha="right",
        va="bottom",
        fontsize=7.8,
        color="#555555",
    )

    plt.tight_layout(rect=(0, 0.035, 1, 0.965))
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    if out_path.suffix.lower() != ".svg":
        fig.savefig(out_path.with_suffix(".svg"), bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

    timeline_frame = pd.DataFrame(
        {
            "Date": timeline,
            "TrendCenter": center,
        }
    )
    for i in range(10):
        timeline_frame[f"BandEdge_{i}"] = boundaries[:, i]
    return timeline_frame


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="绘制黄金长期幂律彩虹图，支持1971年前市场代理价。"
    )
    parser.add_argument("--start", default="1919-01-01", help="绘图起始日期")
    parser.add_argument("--end", default=None, help="历史数据结束日期；默认最新")
    parser.add_argument(
        "--fit-start", default=None, help="拟合起始日期；默认与 --start 相同"
    )
    parser.add_argument("--fit-end", default=None, help="拟合结束日期；默认最新")
    parser.add_argument(
        "--forecast-years", type=int, default=10, help="向未来延伸彩虹带的年数"
    )
    parser.add_argument(
        "--model",
        choices=("power", "curved_power"),
        default="curved_power",
        help="power: 一次log-time幂律；curved_power: 二次log-time趋势",
    )
    parser.add_argument(
        "--pre1971-source",
        choices=("auto", "measuringworth", "base"),
        default="auto",
        help="1971年前代理价来源；提供 --pre1971-csv 时自定义CSV优先",
    )
    parser.add_argument(
        "--pre1971-csv",
        default=None,
        help="自定义1971年前市场代理价CSV；列名 Date + PriceUSD/Price/Close",
    )
    parser.add_argument(
        "--gold-csv",
        default=None,
        help="本地基础金价CSV；不提供则联网下载DataHub月度序列",
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="按最新CPI折算为实际美元价格",
    )
    parser.add_argument(
        "--cpi-csv",
        default=None,
        help="本地CPI CSV；不提供则从FRED下载CPIAUCNS",
    )
    parser.add_argument(
        "--output", default="gold_rainbow_chart.png", help="输出PNG或SVG路径"
    )
    parser.add_argument(
        "--export-data",
        default="gold_rainbow_data.csv",
        help="导出拼接后的历史序列和拟合带CSV；设为空字符串可关闭",
    )
    parser.add_argument(
        "--title", default="黄金长期估值彩虹图", help="图表标题"
    )
    parser.add_argument("--show", action="store_true", help="保存后弹窗显示")
    parser.add_argument(
        "--no-regime-line", action="store_true", help="不绘制1971制度断点"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    session = build_http_session()

    start = pd.Timestamp(args.start).to_period("M").to_timestamp()
    end = (
        pd.Timestamp(args.end).to_period("M").to_timestamp()
        if args.end
        else None
    )
    fit_start = (
        pd.Timestamp(args.fit_start).to_period("M").to_timestamp()
        if args.fit_start
        else start
    )
    fit_end = (
        pd.Timestamp(args.fit_end).to_period("M").to_timestamp()
        if args.fit_end
        else None
    )

    print("[1/5] 读取黄金价格……")
    gold = load_base_gold(session, args.gold_csv)

    print("[2/5] 处理1971年前市场代理价……")
    if args.pre1971_source != "base" or args.pre1971_csv:
        gold = merge_pre1971_proxy(
            base=gold,
            session=session,
            start_year=start.year,
            mode=args.pre1971_source,
            custom_csv=args.pre1971_csv,
        )

    gold = gold[gold["Date"] >= start].copy()
    if end is not None:
        gold = gold[gold["Date"] <= end].copy()
    gold = gold.drop_duplicates("Date", keep="last").sort_values("Date")
    if gold.empty:
        raise DataError("筛选后没有可用金价数据。")

    if args.real:
        print("[3/5] 读取CPI并换算实际价格……")
        cpi = load_cpi(session, args.cpi_csv)
        gold = to_real_price(gold, cpi)
    else:
        print("[3/5] 使用名义美元价格。")

    degree = 1 if args.model == "power" else 2
    print("[4/5] 拟合长期趋势并估计彩虹带……")
    fit = fit_trend(
        data=gold,
        origin=(
            pd.Timestamp("1800-01-01")
            if gold["Date"].min() > pd.Timestamp("1800-01-01")
            else gold["Date"].min() - pd.DateOffset(years=50)
        ),
        fit_start=fit_start,
        fit_end=fit_end,
        degree=degree,
    )

    print("[5/5] 绘图与导出……")
    bands = plot_rainbow(
        data=gold,
        fit=fit,
        output=args.output,
        forecast_years=max(0, args.forecast_years),
        title=args.title,
        real_price=args.real,
        show=args.show,
        regime_line=not args.no_regime_line,
    )

    latest = gold.iloc[-1]
    latest_center = float(
        np.exp(
            predict_log_trend(
                [latest["Date"]], fit.origin, fit
            )[0]
        )
    )
    latest_z = (
        math.log(float(latest["Price"])) - math.log(latest_center)
    ) / fit.sigma
    z_edges = np.linspace(-2.7, 2.7, 10)
    idx = band_index(latest_z, z_edges)

    if args.export_data:
        history = gold.rename(columns={"Price": "ObservedPrice"})
        exported = bands.merge(history, on="Date", how="left")
        export_path = Path(args.export_data)
        export_path.parent.mkdir(parents=True, exist_ok=True)
        exported.to_csv(export_path, index=False, encoding="utf-8-sig")

    print("\n完成：")
    print(f"  图像：{Path(args.output).resolve()}")
    print(f"  矢量图：{Path(args.output).with_suffix('.svg').resolve()}")
    if args.export_data:
        print(f"  数据：{Path(args.export_data).resolve()}")
    print(f"  最新月份：{latest['Date']:%Y-%m}")
    print(f"  最新价格：${latest['Price']:,.2f}/oz")
    print(f"  趋势中枢：${latest_center:,.2f}/oz")
    print(f"  相对中枢：{latest['Price'] / latest_center:.3f}×")
    print(f"  所在区间：{BAND_LABELS[idx]}")
    print(f"  log-price R²：{fit.r2_log:.4f}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (DataError, ValueError, requests.RequestException) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        raise SystemExit(2)
