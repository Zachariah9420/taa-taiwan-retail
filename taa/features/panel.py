# -*- coding: utf-8 -*-
"""
panel.py — 建立 daily master panel（TWD-denominated prices + macro + vol）

關鍵設計：
  1. 所有資產最終用「台幣報酬」表達（Design §5.2）
     - 0050: 直接用 adj_close（已是 TWD）
     - VOO/TLT/IEF/GLD: adj_close × TWD/USD
     - CASH: 合成 1% 年息台幣資產
  2. FRED monthly 資料 lag 3 calendar months（Design §11.4 避免 look-ahead）
  3. 統一 business-day index
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from taa.config import DATA_DIR, DATA_FETCH_START, FRED_LAG_MONTHS, FRED_SERIES

logger = logging.getLogger(__name__)

# 現金假設：1% 年息（Design §6.3.4 defensive 軟機制用 TWD 定存當門檻）
CASH_ANNUAL_YIELD = 0.01


def load_asset_daily(symbol: str) -> pd.DataFrame:
    """載入某個資產的 parquet，回傳含 adj_close 欄位的 DataFrame。"""
    path = DATA_DIR / "raw" / f"{symbol}.parquet"
    if not path.exists():
        logger.warning("  %s: parquet not found (%s)", symbol, path)
        return pd.DataFrame()
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    # yfinance 回傳的 adj_close 為空時 fallback 到 close
    if "adj_close" in df.columns:
        df["price"] = df["adj_close"].fillna(df.get("close"))
    else:
        df["price"] = df["close"]
    df = df[["price"]].dropna()
    return df


def load_fred_series(series_id: str, name: str) -> pd.Series:
    """載入 FRED 系列，回傳 date-indexed Series."""
    path = DATA_DIR / "raw" / "fred" / f"{series_id}_{name}.parquet"
    if not path.exists():
        return pd.Series(dtype=float, name=name)
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    s = df[name] if name in df.columns else df.iloc[:, 0]
    s.name = name
    return s


def _clean_fx_glitches(fx: pd.Series,
                       lo: float = 20.0, hi: float = 40.0) -> pd.Series:
    """
    TWD/USD 歷史 30 年來皆在 [25, 35] 區間。yfinance 偶爾有 glitch
    （如 2014-12-31 = 3.67），視為資料錯誤，換成 NaN 後 ffill。
    """
    out = fx.copy()
    mask_bad = (out < lo) | (out > hi)
    n_bad = int(mask_bad.sum())
    if n_bad > 0:
        logger.info("    _clean_fx_glitches: filtered %d out-of-range points", n_bad)
        out[mask_bad] = np.nan
        out = out.ffill()
    return out


def _detect_and_adjust_splits(price: pd.Series,
                              threshold: float = -0.30) -> pd.Series:
    """
    偵測 |daily return| < threshold 的日子（預設 -30%）視為 stock split，
    往前回溯調整歷史價格，保持序列連續性。

    例：0050 2014-01-02 close 58.7 → 14.6（-75%）= 4:1 split。
        factor = 14.6 / 58.7 = 0.249
        所有 2014-01-02 之前的價格 × 0.249。
    """
    ret = price.pct_change()
    split_days = ret[ret <= threshold].index
    if len(split_days) == 0:
        return price

    out = price.copy()
    for d in split_days:
        idx = out.index.get_loc(d)
        if idx == 0:
            continue
        prev_price = out.iloc[idx - 1]
        cur_price  = out.iloc[idx]
        factor = cur_price / prev_price
        logger.info("    _detect_and_adjust_splits [%s]: split detected, "
                    "factor=%.4f (前一日 %.2f → 當日 %.2f), adjusting priors",
                    d.strftime("%Y-%m-%d"), factor, prev_price, cur_price)
        # 將 d 之前的所有價格 × factor
        out.iloc[:idx] *= factor
    return out


def build_twd_prices(min_date: str = DATA_FETCH_START) -> pd.DataFrame:
    """
    建立 6 個資產的 daily TWD-denominated 價格序列。

    Returns:
      DataFrame indexed by business date, columns = [0050, VOO, TLT, IEF, GLD, CASH]
      每欄是「該資產 1 元投資在 start 日的台幣累計價值」。
    """
    logger.info("Building TWD-denominated price panel...")

    # 載入原始價格
    p_0050 = load_asset_daily("0050")
    p_VOO  = load_asset_daily("VOO")
    p_TLT  = load_asset_daily("TLT")
    p_IEF  = load_asset_daily("IEF")
    p_GLD  = load_asset_daily("GLD")
    p_FX   = load_asset_daily("TWDUSD")   # yfinance TWD=X，值 ~30 (USD→TWD rate)

    if any(df.empty for df in [p_0050, p_VOO, p_TLT, p_IEF, p_GLD, p_FX]):
        logger.error("  One or more assets missing — aborting panel build")
        return pd.DataFrame()

    # 對齊日期（business day）
    # 建立全日期 union，reindex + ffill（週末/假日 forward-fill）
    all_dates = p_0050.index.union(p_VOO.index).union(p_TLT.index) \
                            .union(p_IEF.index).union(p_GLD.index) \
                            .union(p_FX.index)
    all_dates = all_dates.sort_values()

    def reindex_ffill(df: pd.DataFrame) -> pd.Series:
        return df["price"].reindex(all_dates).ffill()

    fx  = _clean_fx_glitches(reindex_ffill(p_FX))
    s0050 = _detect_and_adjust_splits(reindex_ffill(p_0050))
    sVOO  = _detect_and_adjust_splits(reindex_ffill(p_VOO))
    sTLT  = _detect_and_adjust_splits(reindex_ffill(p_TLT))
    sIEF  = _detect_and_adjust_splits(reindex_ffill(p_IEF))
    sGLD  = _detect_and_adjust_splits(reindex_ffill(p_GLD))

    # 台幣化轉換：USD ETF × fx
    panel = pd.DataFrame({
        "0050": s0050,
        "VOO":  sVOO * fx,
        "TLT":  sTLT * fx,
        "IEF":  sIEF * fx,
        "GLD":  sGLD * fx,
    })

    # 篩掉開始時太早的日期（需要有 FX 才能算）
    panel = panel.loc[panel.index >= min_date]
    panel = panel.dropna(how="any")

    # CASH：合成 1% 年化複利 TWD
    # daily_ret = (1+0.01)^(1/252) - 1
    daily_cash_ret = (1.0 + CASH_ANNUAL_YIELD) ** (1.0 / 252) - 1.0
    cash_series = pd.Series(
        [(1.0 + daily_cash_ret) ** i for i in range(len(panel))],
        index=panel.index,
    )
    # scale 到跟其他資產同個數量級以方便視覺化（不影響 return）
    panel["CASH"] = cash_series * 100  # 起始 100 TWD

    logger.info("  Price panel: %d rows × %d assets (%s ~ %s)",
                len(panel), panel.shape[1],
                panel.index.min().strftime("%Y-%m-%d"),
                panel.index.max().strftime("%Y-%m-%d"))
    return panel


def build_macro_panel(date_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    建立宏觀因子 panel，對齊到 daily date_index。
    monthly 系列會 lag 3 個月（Design §11.4 避免 look-ahead）。
    """
    logger.info("Building macro panel (with %d-month FRED lag)...", FRED_LAG_MONTHS)

    # 載入所有 FRED 系列
    series_data = {}
    for series_id, name in FRED_SERIES.items():
        s = load_fred_series(series_id, name)
        if not s.empty:
            series_data[name] = s

    # VIX / MOVE 來自 yfinance
    vix  = load_asset_daily("VIX")["price"].rename("vix")
    move = load_asset_daily("MOVE")["price"].rename("move") \
           if not load_asset_daily("MOVE").empty else pd.Series(dtype=float, name="move")

    # 判斷 monthly vs daily 系列
    # FRED monthly: UNRATE, CPIAUCSL, INDPRO (觀察：index 是月初 YYYY-MM-01)
    # FRED daily: DGS10, DGS2, DGS30, T10Y2Y, BAA10Y
    monthly_series = {"unemployment_rate", "cpi_headline", "industrial_production"}

    aligned = {}
    for name, s in series_data.items():
        if name in monthly_series:
            # Lag 3 個月再 reindex 到 daily + ffill
            # e.g., 2016-01 CPI 3 月後才可用 → shift 3 months forward
            lagged = s.copy()
            lagged.index = lagged.index + pd.DateOffset(months=FRED_LAG_MONTHS)
            aligned[name] = lagged.reindex(date_index, method="ffill")
        else:
            # Daily 系列：直接 reindex + ffill（小於 1 日延遲可接受）
            aligned[name] = s.reindex(date_index, method="ffill")

    # VIX / MOVE 為 daily
    aligned["vix"] = vix.reindex(date_index, method="ffill")
    if not move.empty:
        aligned["move"] = move.reindex(date_index, method="ffill")

    macro = pd.DataFrame(aligned)
    logger.info("  Macro panel: %d rows × %d factors",
                len(macro), macro.shape[1])
    return macro


def build_full_panel(min_date: str = DATA_FETCH_START) -> Dict[str, pd.DataFrame]:
    """
    一鍵建立 price + macro panels，dates aligned.
    Returns:
      {"prices": DataFrame, "macro": DataFrame, "fx": Series}
    """
    logger.info("=" * 60)
    logger.info("Building full daily panel")
    logger.info("=" * 60)

    prices = build_twd_prices(min_date=min_date)
    if prices.empty:
        return {}

    macro = build_macro_panel(prices.index)

    # Raw FX 也保留供 diagnostics
    fx = load_asset_daily("TWDUSD")["price"]
    fx = fx.reindex(prices.index, method="ffill").rename("twd_per_usd")

    return {"prices": prices, "macro": macro, "fx": fx}


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
    )
    panels = build_full_panel()
    if panels:
        logger.info("=" * 60)
        logger.info("Summary:")
        logger.info("  Price panel shape: %s", panels["prices"].shape)
        logger.info("  Macro panel shape: %s", panels["macro"].shape)
        logger.info("  Price range: %s ~ %s",
                    panels["prices"].index.min().strftime("%Y-%m-%d"),
                    panels["prices"].index.max().strftime("%Y-%m-%d"))
