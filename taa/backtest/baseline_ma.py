# -*- coding: utf-8 -*-
"""
baseline_ma.py — 路徑 A：Meb Faber GTAA-5 10-month MA 信號

Design §6.2 規格：
  for each asset in [0050, VOO, TLT, IEF, GLD]:
      if close[month-end] > MA(10 month):
          weight[asset] = 20%
      else:
          weight[asset] = 0%  (那 20% 放 CASH)
"""
from __future__ import annotations
import logging
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Design §6.2：5 個風險資產均配
RISK_ASSETS = ["0050", "VOO", "TLT", "IEF", "GLD"]
BASELINE_WEIGHT = 1.0 / len(RISK_ASSETS)   # 0.20


def compute_10m_ma_signal(monthly_prices: pd.DataFrame) -> pd.DataFrame:
    """
    月頻 10-month MA 信號。
    Returns: DataFrame, index=month_end, cols=assets, value=bool（True = above MA）
    """
    ma_10 = monthly_prices.rolling(10, min_periods=10).mean()
    signal = monthly_prices > ma_10
    # 前 10 個月沒有 MA，視為 False（不持有）
    signal = signal.where(ma_10.notna(), False)
    return signal


def build_ma_weights(monthly_prices: pd.DataFrame,
                     cash_ticker: str = "CASH") -> pd.DataFrame:
    """
    產出月頻 target weights。
    - 每個風險資產若 above MA，則分配 20%；否則 0%
    - 未分配的部分全進 CASH

    Returns: DataFrame, index=month_end, cols=all assets (含 CASH), sum=1
    """
    all_assets = RISK_ASSETS + [cash_ticker]

    signal = compute_10m_ma_signal(monthly_prices[RISK_ASSETS])
    # signal 是 bool → 轉 weight
    weights = signal.astype(float) * BASELINE_WEIGHT
    # 剩下的進 CASH
    weights[cash_ticker] = 1.0 - weights.sum(axis=1)
    # 避免極端浮點誤差
    weights = weights.clip(lower=0)
    # 重新 normalize
    row_sums = weights.sum(axis=1)
    weights = weights.div(row_sums, axis=0)
    # 重排 columns 到 all_assets 順序
    weights = weights[all_assets]

    logger.info("MA signal weights: %d months", len(weights))
    logger.info("  平均 CASH 占比：%.1f%%",
                weights[cash_ticker].mean() * 100)
    logger.info("  平均風險資產數：%.2f / 5",
                (weights[RISK_ASSETS] > 0).sum(axis=1).mean())
    return weights


def run_path_a_baseline(monthly_prices: pd.DataFrame,
                        monthly_returns: pd.DataFrame,
                        initial_capital: float = 100_000,
                        ) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """
    跑完整 Path A backtest。

    Returns:
      (equity, weights, diag)
    """
    from taa.backtest.simulator import simulate_portfolio

    weights = build_ma_weights(monthly_prices)
    equity, diag = simulate_portfolio(
        target_weights=weights,
        monthly_returns=monthly_returns,
        initial_capital=initial_capital,
    )
    return equity, weights, diag
