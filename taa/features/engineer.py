# -*- coding: utf-8 -*-
"""
engineer.py — 計算 61 個特徵（Design §5.3 規格）

特徵結構：
  Per-asset × 6 (0050/VOO/TLT/IEF/GLD/CASH)：
    • 動量 1M, 3M, 12M        → 18
    • 相對動量（12M vs cross-section mean）→ 6
    • 趨勢（10-month MA 位置）  → 6
    • 波動 20d, 60d, 252d       → 18
    • Vol of vol (60d)          → 6
    小計 54

  Shared macro × 5:
    • yield_curve_slope (T10Y2Y)
    • vix_level
    • vix_1m_change
    • credit_spread (BAA10Y)
    • usd_momentum (TWDUSD 12M return)

  Cross-asset × 2:
    • stock_bond_corr (VOO vs TLT, 60d rolling)
    • stock_gold_corr (VOO vs GLD, 60d rolling)

  Total: 54 + 5 + 2 = 61 ✓
"""
from __future__ import annotations
import logging
from typing import Dict

import numpy as np
import pandas as pd

from taa.config import UNIVERSE

logger = logging.getLogger(__name__)

ASSETS = list(UNIVERSE.keys())  # ["0050", "VOO", "TLT", "IEF", "GLD", "CASH"]

SQRT_252 = np.sqrt(252)

# 月頻取樣常數：12 月 ≈ 252 交易日；1M ≈ 21 交易日
BUSINESS_DAYS = {
    "1M":  21,
    "3M":  63,
    "6M":  126,
    "12M": 252,
}


def _momentum(prices: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """
    N-day 總報酬：price_t / price_{t-N} - 1
    在 daily 網格上計算，後面 monthly sampler 取月底值
    """
    return prices / prices.shift(window_days) - 1.0


def _relative_momentum_12m(prices: pd.DataFrame) -> pd.DataFrame:
    """
    相對動量 12M：asset_12M_return - cross-sectional mean
    排除 CASH（動量常數，無訊息量）
    """
    mom_12m = _momentum(prices, BUSINESS_DAYS["12M"])
    # 橫截面平均（只用風險資產）
    risk_assets = [a for a in ASSETS if a != "CASH"]
    xs_mean = mom_12m[risk_assets].mean(axis=1)
    # 每個資產 - xs mean
    return mom_12m.subtract(xs_mean, axis=0)


def _trend_10m_ma(prices: pd.DataFrame) -> pd.DataFrame:
    """
    10-month MA 位置：price / MA(10M) - 1
    10 month ≈ 210 business days
    """
    ma = prices.rolling(210, min_periods=60).mean()
    return prices / ma - 1.0


def _volatility(prices: pd.DataFrame, window_days: int) -> pd.DataFrame:
    """
    年化 realized volatility：std(daily_ret) × √252
    """
    ret = prices.pct_change()
    return ret.rolling(window_days, min_periods=window_days // 2).std() * SQRT_252


def _vol_of_vol(prices: pd.DataFrame, vol_window: int = 20,
                vov_window: int = 60) -> pd.DataFrame:
    """
    Vol of vol：std of 20d vol over last 60 days.
    """
    vol = _volatility(prices, vol_window)
    return vol.rolling(vov_window, min_periods=vov_window // 2).std()


def _cross_asset_correlation(
    prices: pd.DataFrame,
    a1: str,
    a2: str,
    window_days: int = 60,
) -> pd.Series:
    """Rolling 60-day correlation of two assets' daily returns."""
    ret1 = prices[a1].pct_change()
    ret2 = prices[a2].pct_change()
    return ret1.rolling(window_days, min_periods=30).corr(ret2)


def _macro_features(macro: pd.DataFrame, fx: pd.Series) -> pd.DataFrame:
    """
    宏觀 5 個 + cross-asset 共用特徵的 macro 部分。
    """
    feat = pd.DataFrame(index=macro.index)

    # 1. Yield curve slope
    if "yield_curve_slope" in macro.columns:
        feat["macro_yield_slope"] = macro["yield_curve_slope"]
    elif "us_yield_10y" in macro.columns and "us_yield_2y" in macro.columns:
        feat["macro_yield_slope"] = macro["us_yield_10y"] - macro["us_yield_2y"]

    # 2. VIX level
    if "vix" in macro.columns:
        feat["macro_vix_level"] = macro["vix"]

        # 3. VIX 1M change (21 trading days)
        feat["macro_vix_1m_change"] = macro["vix"] / macro["vix"].shift(21) - 1.0

    # 4. Credit spread
    if "credit_spread_baa" in macro.columns:
        feat["macro_credit_spread"] = macro["credit_spread_baa"]

    # 5. USD momentum
    # TWD=X is USD→TWD rate. If rate rises, USD strong / TWD weak.
    # usd_momentum = TWDUSD 12M return
    feat["macro_usd_momentum_12m"] = fx / fx.shift(BUSINESS_DAYS["12M"]) - 1.0

    return feat


def compute_all_features(
    prices: pd.DataFrame,
    macro: pd.DataFrame,
    fx: pd.Series,
) -> pd.DataFrame:
    """
    核心：計算所有 61 個特徵。
    Returns daily-indexed DataFrame with 61 columns.
    """
    logger.info("=" * 60)
    logger.info("Computing 61 features (daily grid)")
    logger.info("=" * 60)

    feats: Dict[str, pd.Series] = {}

    # ── Per-asset (54 features) ──────────────────────────────────────────
    # A. 動量 1M/3M/12M (18)
    for window, days in [("1M", BUSINESS_DAYS["1M"]),
                         ("3M", BUSINESS_DAYS["3M"]),
                         ("12M", BUSINESS_DAYS["12M"])]:
        mom = _momentum(prices, days)
        for asset in ASSETS:
            feats[f"mom_{window}_{asset}"] = mom[asset]

    # B. 相對動量 12M (6)
    rel_mom = _relative_momentum_12m(prices)
    for asset in ASSETS:
        feats[f"rel_mom_12M_{asset}"] = rel_mom[asset]

    # C. 趨勢 10M MA (6)
    trend = _trend_10m_ma(prices)
    for asset in ASSETS:
        feats[f"trend_10M_MA_{asset}"] = trend[asset]

    # D. 波動 20d/60d/252d (18)
    for win_name, win_days in [("20d", 20), ("60d", 60), ("252d", 252)]:
        vol = _volatility(prices, win_days)
        for asset in ASSETS:
            feats[f"vol_{win_name}_{asset}"] = vol[asset]

    # E. Vol of vol (6)
    vov = _vol_of_vol(prices)
    for asset in ASSETS:
        feats[f"vov_60d_{asset}"] = vov[asset]

    # ── Shared macro (5) ──────────────────────────────────────────────────
    macro_feats = _macro_features(macro, fx)
    for col in macro_feats.columns:
        feats[col] = macro_feats[col]

    # ── Cross-asset (2) ───────────────────────────────────────────────────
    feats["xa_stock_bond_corr_60d"] = _cross_asset_correlation(prices, "VOO", "TLT", 60)
    feats["xa_stock_gold_corr_60d"] = _cross_asset_correlation(prices, "VOO", "GLD", 60)

    # 合併
    df = pd.DataFrame(feats)
    df.index = prices.index

    logger.info("  Total features: %d", df.shape[1])
    logger.info("  Coverage: %d rows (%s ~ %s)",
                len(df),
                df.index.min().strftime("%Y-%m-%d"),
                df.index.max().strftime("%Y-%m-%d"))

    # Diagnostic: 每欄 non-null 比例
    coverage = df.notna().mean()
    min_cov = coverage.min()
    max_cov = coverage.max()
    logger.info("  Feature coverage: min=%.1f%%  max=%.1f%%",
                min_cov * 100, max_cov * 100)

    return df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
    )
    from taa.features.panel import build_full_panel
    panels = build_full_panel()
    if panels:
        feats = compute_all_features(
            panels["prices"], panels["macro"], panels["fx"],
        )
        logger.info("=" * 60)
        logger.info("Feature matrix: %s", feats.shape)
        logger.info("=" * 60)
