# -*- coding: utf-8 -*-
"""
benchmarks.py — Design §8.1 四個 benchmarks

1. 100% 0050 Buy&Hold — v3 結案最終配置
2. 60/40 Portfolio (0050/TLT 台幣計價) — 經典被動分散
3. Equal-weight 6-asset Buy&Hold — 完全被動均配
4. Meb Faber GTAA-5 (路徑 A 本身，在 baseline_ma.py)
"""
from __future__ import annotations
import logging
from typing import Dict

import pandas as pd

from taa.backtest.simulator import (
    simulate_portfolio,
    equal_weight_weights,
    buy_and_hold_weights,
    sixty_forty_weights,
)

logger = logging.getLogger(__name__)


def run_benchmarks(monthly_prices: pd.DataFrame,
                   monthly_returns: pd.DataFrame,
                   initial_capital: float = 100_000,
                   ) -> Dict[str, Dict]:
    """
    跑 3 個被動 benchmarks（Path A GTAA-5 在 baseline_ma.py 獨立計算）。

    Returns: {"name": {"equity": Series, "weights": DataFrame, "diag": DataFrame}}
    """
    all_assets = list(monthly_prices.columns)
    idx = monthly_prices.index

    results = {}

    # 1. 100% 0050 B&H
    w_0050 = buy_and_hold_weights(idx, "0050", all_assets)
    eq, diag = simulate_portfolio(w_0050, monthly_returns, initial_capital)
    results["100pct_0050"] = {"equity": eq, "weights": w_0050, "diag": diag}
    logger.info("  100pct 0050 B&H: %d months, final = %.0f",
                len(eq), eq.iloc[-1])

    # 2. 60/40 (0050/TLT)
    w_6040 = sixty_forty_weights(idx, "0050", "TLT", all_assets)
    eq, diag = simulate_portfolio(w_6040, monthly_returns, initial_capital)
    results["60_40_0050_TLT"] = {"equity": eq, "weights": w_6040, "diag": diag}
    logger.info("  60/40 (0050/TLT): %d months, final = %.0f",
                len(eq), eq.iloc[-1])

    # 3. Equal-weight 6-asset
    w_eq = equal_weight_weights(idx, all_assets)
    eq, diag = simulate_portfolio(w_eq, monthly_returns, initial_capital)
    results["equal_weight_6"] = {"equity": eq, "weights": w_eq, "diag": diag}
    logger.info("  Equal-weight 6-asset: %d months, final = %.0f",
                len(eq), eq.iloc[-1])

    return results
