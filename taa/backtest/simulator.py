# -*- coding: utf-8 -*-
"""
simulator.py — 月頻 portfolio simulator（路徑 A + 路徑 B + benchmarks 共用）

Design §7.2-7.4 執行假設：
  - 訊號在 month-end 產生
  - 下月第一個交易日開盤執行
  - 每月 rebalance
  - TC 按每個資產 per-side 應用（由 ASSET_TC_PER_SIDE 配置）

簡化假設：以 monthly_close 當成「該月的最終實現價」，
weights[t] 套用在 returns[t+1] 上（標準 monthly backtest convention）。
"""
from __future__ import annotations
import logging
from typing import Dict, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─── Design §7.3 交易成本（per side）────────────────────────────────────
# 0050: 手續費 0.1425% + ETF 證交稅 0.1%（賣方）+ 滑價 0.1% → 單邊約 0.245%
# 美股: 複委託 0.5% + 滑價 0.1% → 單邊約 0.6%
# CASH: 0
ASSET_TC_PER_SIDE: Dict[str, float] = {
    "0050": 0.001425 + 0.001 + 0.001,   # 0.3425% (買/賣皆算，賣單含稅)
    "VOO":  0.005 + 0.001,               # 0.6%
    "TLT":  0.005 + 0.001,
    "IEF":  0.005 + 0.001,
    "GLD":  0.005 + 0.001,
    "CASH": 0.0,
}

# 保守估計：實際 0050 買方不含稅，這裡用對稱估計（稍高）符合 design §7.4 保守原則


def apply_tc(prev_weights: pd.Series, new_weights: pd.Series) -> float:
    """
    計算 rebalance TC（單一月份）。
    cost = Σ_i |Δw_i| × tc_per_side_i
    回傳：總 TC 成本占組合價值比例（例 0.005 = 0.5%）
    """
    delta = (new_weights - prev_weights).abs()
    cost = sum(delta.get(a, 0) * ASSET_TC_PER_SIDE.get(a, 0) for a in delta.index)
    return float(cost)


def drift_weights(weights: pd.Series, returns: pd.Series) -> pd.Series:
    """
    月初權重 + 當月資產報酬 → 月末漂移後權重。
    用於計算「下次 rebalance 前的實際倉位」。
    """
    new_value = weights * (1.0 + returns)
    total = new_value.sum()
    if total <= 0:
        return weights
    return new_value / total


def simulate_portfolio(
    target_weights: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    initial_capital: float = 100_000,
) -> Tuple[pd.Series, pd.DataFrame]:
    """
    模擬月頻 rebalance portfolio。

    Args:
      target_weights : DataFrame index=month_end, cols=assets, 每列 sum=1
                       表示「在 month t 結束時選的權重，套用到 month t+1 的報酬」
      monthly_returns: DataFrame 同 index, 同 cols, 該月實現報酬
      initial_capital: 初始台幣

    Returns:
      (equity : pd.Series,        # index=month_end, 組合淨值
       diagnostics : pd.DataFrame) # per-month TC / turnover / port_ret
    """
    # 對齊
    common = target_weights.index.intersection(monthly_returns.index)
    weights = target_weights.loc[common].copy()
    returns = monthly_returns.loc[common].copy()

    assets = weights.columns.tolist()
    equity = [initial_capital]
    dates  = [weights.index[0]]
    diag_rows = []

    prev_drifted = pd.Series(0.0, index=assets)

    for i in range(len(weights) - 1):
        t      = weights.index[i]
        t_next = weights.index[i + 1]
        w_t    = weights.iloc[i].reindex(assets).fillna(0.0)
        r_t_next = returns.iloc[i + 1].reindex(assets).fillna(0.0)

        # TC: 從 prev_drifted（上月末真實持有倉位）rebalance 到 w_t
        if i == 0:
            turnover = w_t.abs().sum() / 2   # 初始買入 = 1
            tc_cost = sum(w_t[a] * ASSET_TC_PER_SIDE.get(a, 0) for a in assets)
        else:
            turnover = (w_t - prev_drifted).abs().sum() / 2
            tc_cost  = apply_tc(prev_drifted, w_t)

        # 扣 TC 後 portfolio 剩多少
        after_tc = equity[-1] * (1 - tc_cost)

        # 當月組合報酬
        port_ret = float((w_t * r_t_next).sum())
        new_value = after_tc * (1 + port_ret)

        # 月底漂移權重（下次迴圈用）
        prev_drifted = drift_weights(w_t, r_t_next)

        equity.append(new_value)
        dates.append(t_next)
        diag_rows.append({
            "date":      t_next,
            "tc_cost":   tc_cost,
            "turnover":  turnover,
            "port_ret":  port_ret,
            "equity":    new_value,
        })

    eq_series = pd.Series(equity, index=pd.DatetimeIndex(dates), name="equity")
    diag_df   = pd.DataFrame(diag_rows).set_index("date")
    return eq_series, diag_df


def equal_weight_weights(monthly_index: pd.DatetimeIndex,
                         assets: list) -> pd.DataFrame:
    """Equal-weight 6-asset 當 benchmark。"""
    w = 1.0 / len(assets)
    return pd.DataFrame(w, index=monthly_index, columns=assets)


def buy_and_hold_weights(monthly_index: pd.DatetimeIndex,
                         single_asset: str,
                         all_assets: list) -> pd.DataFrame:
    """Single-asset buy & hold benchmark (e.g., 100% 0050)."""
    df = pd.DataFrame(0.0, index=monthly_index, columns=all_assets)
    df[single_asset] = 1.0
    return df


def sixty_forty_weights(monthly_index: pd.DatetimeIndex,
                        equity_ticker: str,
                        bond_ticker: str,
                        all_assets: list) -> pd.DataFrame:
    """60/40 equity/bond benchmark."""
    df = pd.DataFrame(0.0, index=monthly_index, columns=all_assets)
    df[equity_ticker] = 0.6
    df[bond_ticker]   = 0.4
    return df
