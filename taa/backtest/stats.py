# -*- coding: utf-8 -*-
"""
stats.py — Performance metrics

Design §8 要求指標：
  年化報酬、Sharpe、MaxDD、勝月率、換手率、Calmar、總報酬、最差月度、最差年度
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


@dataclass
class PerfStats:
    n_months:       int     = 0
    total_return:   float   = 0.0
    annual_return:  float   = 0.0
    annual_vol:     float   = 0.0
    sharpe:         float   = 0.0
    max_drawdown:   float   = 0.0
    calmar:         float   = 0.0
    win_month_rate: float   = 0.0
    worst_month:    float   = 0.0
    best_month:     float   = 0.0
    worst_year:     float   = 0.0
    avg_turnover:   float   = 0.0
    total_tc:       float   = 0.0


def compute_stats(equity: pd.Series,
                  diag: Optional[pd.DataFrame] = None,
                  rf_annual: float = 0.01) -> PerfStats:
    """從 equity curve 計算績效指標。"""
    eq = equity.dropna()
    if len(eq) < 2:
        return PerfStats()

    monthly_ret = eq.pct_change().dropna()
    n_months    = len(monthly_ret)

    total_ret = eq.iloc[-1] / eq.iloc[0] - 1
    n_years   = n_months / 12.0
    ann_ret   = (eq.iloc[-1] / eq.iloc[0]) ** (1.0 / max(n_years, 0.1)) - 1

    ann_vol = float(monthly_ret.std()) * np.sqrt(12)

    rf_monthly = (1 + rf_annual) ** (1/12) - 1
    excess_ret = monthly_ret - rf_monthly
    sharpe = (excess_ret.mean() / monthly_ret.std()) * np.sqrt(12) \
             if monthly_ret.std() > 0 else 0.0

    roll_max = eq.cummax()
    dd = eq / roll_max - 1
    max_dd = float(abs(dd.min()))

    calmar = ann_ret / max_dd if max_dd > 0 else float("inf")

    # 勝月率（vs 0 absolute）
    win_rate = float((monthly_ret > 0).mean())

    # 年度最差
    yearly = (1 + monthly_ret).groupby(monthly_ret.index.year).prod() - 1
    worst_year = float(yearly.min()) if len(yearly) > 0 else 0.0

    # Turnover / TC（若有提供 diag）
    avg_turnover = 0.0
    total_tc     = 0.0
    if diag is not None and "turnover" in diag.columns:
        avg_turnover = float(diag["turnover"].mean())
    if diag is not None and "tc_cost" in diag.columns:
        total_tc = float(diag["tc_cost"].sum())

    return PerfStats(
        n_months       = n_months,
        total_return   = float(total_ret),
        annual_return  = float(ann_ret),
        annual_vol     = ann_vol,
        sharpe         = float(sharpe),
        max_drawdown   = max_dd,
        calmar         = float(calmar) if calmar != float("inf") else 99.0,
        win_month_rate = win_rate,
        worst_month    = float(monthly_ret.min()),
        best_month     = float(monthly_ret.max()),
        worst_year     = worst_year,
        avg_turnover   = avg_turnover,
        total_tc       = total_tc,
    )


def win_vs_benchmark_rate(port_eq: pd.Series,
                          bench_eq: pd.Series) -> float:
    """勝月率：組合月報酬 > benchmark 月報酬的比例（Design §8.2 key metric）。"""
    pr = port_eq.pct_change().dropna()
    br = bench_eq.pct_change().dropna()
    common = pr.index.intersection(br.index)
    if len(common) < 2:
        return 0.0
    return float((pr.loc[common] > br.loc[common]).mean())
