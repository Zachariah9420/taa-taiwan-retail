# -*- coding: utf-8 -*-
"""
Track 1 Config — 把 TRACK1_DESIGN_v1.2 所有規格鎖進程式碼。

一旦此檔 commit，不可修改（pre-commit locked）。
修改 = 研究作廢。
"""
from __future__ import annotations

from pathlib import Path
from dotenv import load_dotenv
import os

# ─── 路徑 ────────────────────────────────────────────────────────────────────
ROOT_DIR    = Path(__file__).resolve().parent.parent
DATA_DIR    = ROOT_DIR / "taa" / "data"
REPORTS_DIR = ROOT_DIR / "output" / "reports"
DATA_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# ─── API keys（from .env，never hardcode）──────────────────────────────────
load_dotenv(ROOT_DIR / ".env")

FRED_API_KEY   = os.getenv("FRED_API_KEY", "")
FINMIND_TOKEN  = os.getenv("FINMIND_TOKEN", "")

if not FRED_API_KEY:
    import warnings
    warnings.warn("FRED_API_KEY 未設定，宏觀因子抓取會失敗。複製 .env.example 成 .env 並填入。")

# ─── Design v1.2 §4.1 Asset Universe（鎖死）──────────────────────────────
UNIVERSE = {
    "0050":    {"source": "finmind",  "ticker": "0050",   "category": "TW Equity",  "baseline_weight": 0.20},
    "VOO":     {"source": "yfinance", "ticker": "VOO",    "category": "US Equity",  "baseline_weight": 0.20},
    "TLT":     {"source": "yfinance", "ticker": "TLT",    "category": "US LT Bond", "baseline_weight": 0.20},
    "IEF":     {"source": "yfinance", "ticker": "IEF",    "category": "US MT Bond", "baseline_weight": 0.15},
    "GLD":     {"source": "yfinance", "ticker": "GLD",    "category": "Gold",       "baseline_weight": 0.15},
    "CASH":    {"source": "synthetic","ticker": "CASH",   "category": "Cash",       "baseline_weight": 0.10},
}

# ─── Design v1.2 §6.3 MVO 差異化上限 ─────────────────────────────────────
WEIGHT_CAPS = {
    "0050": 0.40,
    "VOO":  0.40,
    "TLT":  0.50,
    "IEF":  0.50,
    "GLD":  0.30,
    "CASH": 1.00,
}

# ─── Design v1.2 §6.3.4 Defensive 軟機制參數 ─────────────────────────────
LAMBDA_BASE       = 2.0
LAMBDA_DEFENSIVE  = 3.0   # = LAMBDA_BASE × 1.5

# ─── Design v1.2 §7.1 資料分段（鎖死）─────────────────────────────────────
WARMUP_START   = "2010-01-01"
WARMUP_END     = "2015-12-31"
TEST_START     = "2016-01-01"
TEST_END       = "2023-12-31"
HOLDOUT_START  = "2024-01-01"
HOLDOUT_END    = "2026-03-31"

DATA_FETCH_START = "2009-01-01"  # 多留 1 年當動量 lookback 緩衝
DATA_FETCH_END   = "2026-04-30"  # 最新可得資料

# ─── Design v1.2 §7.2 Walk-forward 規格 ─────────────────────────────────
TRAIN_WINDOW_MONTHS = 60
REBALANCE_FREQ      = "ME"   # pandas "month-end"

# ─── Design v1.2 §7.3 執行假設 ─────────────────────────────────────────
# 成交價 = 下月第一交易日 open × (1 ± slippage)
ENTRY_SLIPPAGE_BPS = 10   # 0.1%
# 台股 0050 交易成本（單邊）
TW_FEE_RATE        = 0.001425
TW_ETF_TAX         = 0.001      # ETF 證交稅 0.1%
# 美股複委託（單邊）
US_BROKER_FEE      = 0.005      # 0.5%

# Min asset alloc threshold（避免小額分配）
MIN_ALLOC_TWD      = 3000
INITIAL_CAPITAL    = 100_000    # 100k TWD

# ─── Design v1.2 §8.2 Pass 門檻（鎖死）────────────────────────────────
PASS_THRESHOLDS = {
    "annual_return_vs_60_40":  0.02,  # benchmark + 2pp
    "sharpe_min":              1.20,
    "max_drawdown_max":        0.25,
    "win_month_rate_min":      0.52,
    "turnover_max":            0.30,  # monthly
    "calmar_min":              1.00,
}

# ─── Design v1.2 §8.3 Fail 觸發 ────────────────────────────────────────
FAIL_TRIGGERS = {
    "annual_return_below":     "60/40 benchmark",
    "sharpe_below":            1.00,
    "maxdd_above":              0.25,
    "annual_loss_below":       -0.15,    # any yearly loss > 15%
    "monthly_turnover_above":   0.80,
}

# ─── Design v1.2 §8.4 Sanity Check thresholds（相對 0050 benchmark）──
SANITY_LEVEL_1_MULTIPLIER = 1.3   # annual > bench × 1.3 or Sharpe > 1.8
SANITY_LEVEL_1_SHARPE      = 1.8
SANITY_LEVEL_2_MULTIPLIER = 1.5
SANITY_LEVEL_2_SHARPE      = 2.5
SANITY_LEVEL_3_MULTIPLIER = 2.0
SANITY_LEVEL_3_SHARPE      = 3.0

# ─── Design v1.2 §5.1 FRED 宏觀因子清單 ──────────────────────────────
# 官方系列代碼：https://fred.stlouisfed.org/
#
# 2026-04-22 實作備註（audit trail）：
#   NAPM (ISM PMI) FRED 系列已於 2017 後停止更新（Institute for Supply
#     Management 撤回授權）。用 INDPRO（工業生產指數）當替代，代表工業活動。
#   BAMLC0A0CM (IG OAS) FRED 歷史僅從 2023 開始，不足以覆蓋 2010-2026。
#     改用 BAA10Y-DGS10 當 credit spread proxy（Moody's Baa vs 10Y Treasury）。
# 策略 signal 不變，data source 實作替代。
FRED_SERIES = {
    "UNRATE":      "unemployment_rate",          # 失業率
    "CPIAUCSL":    "cpi_headline",               # CPI (All Urban Consumers)
    "DGS10":       "us_yield_10y",               # 10Y 美債殖利率
    "DGS2":        "us_yield_2y",                # 2Y 美債殖利率
    "DGS30":       "us_yield_30y",               # 30Y 美債殖利率
    "T10Y2Y":      "yield_curve_slope",          # 10Y-2Y slope（衰退預警）
    "INDPRO":      "industrial_production",      # 工業生產（ISM PMI 的替代）
    "BAA10Y":      "credit_spread_baa",          # Moody's Baa vs 10Y (credit spread)
}

# FRED 延遲（design §11.4 要求 lag 3 月避免 look-ahead）
FRED_LAG_MONTHS = 3
