# -*- coding: utf-8 -*-
"""
monthly.py — 月頻取樣 + walk-forward panel 建立

Design §7.1:
  Warmup:  2010-01 ~ 2015-12
  Test:    2016-01 ~ 2023-12（96 個月）
  Hold-out: 2024-01 ~ 2026-03（27 個月）

Sampling 規則：每月最後一個交易日的特徵值。
"""
from __future__ import annotations
import logging
from typing import Dict

import numpy as np
import pandas as pd

from taa.config import (
    UNIVERSE, TEST_START, TEST_END, HOLDOUT_START, HOLDOUT_END,
)

logger = logging.getLogger(__name__)

ASSETS = list(UNIVERSE.keys())


def resample_to_month_end(df: pd.DataFrame) -> pd.DataFrame:
    """取每月最後一個交易日的值。"""
    return df.resample("ME").last()


def compute_forward_returns(prices_monthly: pd.DataFrame) -> pd.DataFrame:
    """
    計算每個資產的「下個月報酬」作為 label（P3/P4 用）。
    next_return[t] = price[t+1] / price[t] - 1
    即：在 month t 選倉位，到 month t+1 實現的報酬。
    """
    return prices_monthly.pct_change().shift(-1)


def build_monthly_panel(
    daily_features: pd.DataFrame,
    daily_prices: pd.DataFrame,
) -> Dict[str, pd.DataFrame]:
    """
    把 daily features + daily TWD prices 轉成 monthly panel。

    Returns:
      {
        "features":  monthly feature matrix (index=month-end, cols=61),
        "prices":    monthly TWD prices (index=month-end, cols=6 assets),
        "returns":   monthly asset realized returns (T-1 → T),
        "forward":   monthly forward returns (label, T → T+1),
      }
    """
    logger.info("=" * 60)
    logger.info("Building monthly panel")
    logger.info("=" * 60)

    # Feature: 月底取樣
    feats_monthly = resample_to_month_end(daily_features)
    logger.info("  Monthly features: %s", feats_monthly.shape)

    # Prices: 月底取樣
    prices_monthly = resample_to_month_end(daily_prices)
    logger.info("  Monthly prices: %s", prices_monthly.shape)

    # Realized returns（月報酬）
    returns = prices_monthly.pct_change()

    # Forward returns（label，P3/P4 訓練用）
    forward = compute_forward_returns(prices_monthly)

    # 診斷
    test_range  = (feats_monthly.index >= TEST_START) & (feats_monthly.index <= TEST_END)
    hold_range  = (feats_monthly.index >= HOLDOUT_START) & (feats_monthly.index <= HOLDOUT_END)
    logger.info("  Test period (2016-01 ~ 2023-12): %d months",
                int(test_range.sum()))
    logger.info("  Hold-out period (2024-01 ~ 2026-03): %d months",
                int(hold_range.sum()))

    return {
        "features": feats_monthly,
        "prices":   prices_monthly,
        "returns":  returns,
        "forward":  forward,
    }


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
    )
    from taa.features.panel import build_full_panel
    from taa.features.engineer import compute_all_features

    panels = build_full_panel()
    if panels:
        daily_feats = compute_all_features(
            panels["prices"], panels["macro"], panels["fx"],
        )
        monthly = build_monthly_panel(daily_feats, panels["prices"])
        logger.info("=" * 60)
        logger.info("Done. Monthly feature shape: %s", monthly["features"].shape)
