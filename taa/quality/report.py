# -*- coding: utf-8 -*-
"""
quality/report.py — 產出 P1 deliverable: 資料品質報告

關鍵驗證（Design §5.2 + §11.4）：
  1. 每支資產的覆蓋率、缺失日、極端跳動
  2. 匯率計算驗證：2022 TLT USD 跌 31% vs 台幣計價實際損失（design §5.2 sanity check）
  3. FRED lag 驗證：確認宏觀資料有足夠 3 月 lag 空間
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from taa.config import DATA_DIR, REPORTS_DIR, DATA_FETCH_START, DATA_FETCH_END

logger = logging.getLogger(__name__)

_SEP = "=" * 70


def load_raw(symbol: str) -> pd.DataFrame:
    """Load raw data with fallback to different path."""
    p1 = DATA_DIR / "raw" / f"{symbol}.parquet"
    if p1.exists():
        return pd.read_parquet(p1)
    return pd.DataFrame()


def per_asset_stats(df: pd.DataFrame, symbol: str) -> dict:
    if df.empty:
        return {"symbol": symbol, "status": "MISSING", "rows": 0}
    price_col = "close" if "close" in df.columns else "adj_close"
    if price_col not in df.columns:
        return {"symbol": symbol, "status": "NO_CLOSE", "rows": len(df)}

    px = df[price_col].dropna()
    ret = px.pct_change().dropna()
    extreme_days = (ret.abs() > 0.20).sum()   # >20% 單日 = 極端

    # 完整交易日預期（粗估：每月 ~21 個交易日）
    date_span_days = (px.index[-1] - px.index[0]).days
    expected_trading_days = int(date_span_days * 252 / 365)
    coverage = len(px) / expected_trading_days if expected_trading_days > 0 else 0

    return {
        "symbol":          symbol,
        "status":          "OK",
        "rows":            len(df),
        "date_min":        px.index.min().strftime("%Y-%m-%d"),
        "date_max":        px.index.max().strftime("%Y-%m-%d"),
        "coverage_pct":    round(coverage * 100, 1),
        "n_extreme_days":  int(extreme_days),
        "return_mean_pct": round(ret.mean() * 100, 3),
        "return_std_pct":  round(ret.std() * 100, 3),
        "min_price":       float(px.min()),
        "max_price":       float(px.max()),
    }


def verify_fx_calculation(etfs: Dict[str, pd.DataFrame],
                          fx: pd.DataFrame) -> dict:
    """
    Design §5.2 sanity check:
      「2022 年 TLT 跌了 31%（USD）但台幣同時貶值 10%，實際台幣計價損失「只」有 23%。」

    這裡驗證我們的匯率處理後，TLT 2022 台幣報酬 ≈ -23%。
    """
    tlt = etfs.get("TLT")
    if tlt is None or tlt.empty or fx.empty:
        return {"status": "NO_DATA"}

    # 2022 年開始 / 結束 USD 價格
    tlt_close = tlt["close"] if "close" in tlt.columns else tlt["adj_close"]
    fx_close  = fx["close"]   if "close"   in fx.columns  else fx["adj_close"]

    # 對齊日期
    tlt_2022 = tlt_close.loc["2022-01-01":"2022-12-31"]
    fx_2022  = fx_close.loc["2022-01-01":"2022-12-31"]

    if len(tlt_2022) < 20 or len(fx_2022) < 20:
        return {"status": "INSUFFICIENT_2022_DATA"}

    # USD 計價報酬
    usd_ret = tlt_2022.iloc[-1] / tlt_2022.iloc[0] - 1

    # FX: yfinance TWD=X 是 USD→TWD rate（~30）。台幣貶值 = 此值上升。
    fx_change = fx_2022.iloc[-1] / fx_2022.iloc[0] - 1

    # 台幣計價 TLT 報酬 = (TLT_USD × TWD)_end / (TLT_USD × TWD)_start - 1
    twd_value_end   = tlt_2022.iloc[-1] * fx_2022.iloc[-1]
    twd_value_start = tlt_2022.iloc[0]  * fx_2022.iloc[0]
    twd_ret = twd_value_end / twd_value_start - 1

    return {
        "status":          "OK",
        "tlt_usd_return":  round(float(usd_ret)  * 100, 2),
        "fx_change":       round(float(fx_change)* 100, 2),
        "tlt_twd_return":  round(float(twd_ret)  * 100, 2),
        "expected_approx": "USD ~-31%, TWD ~-23% (if TWD depreciated ~10%)",
    }


def build_report() -> Path:
    """產出 P1 deliverable md report。"""
    logger.info("=== Building P1 Data Quality Report ===")

    # 載入
    etf_symbols = ["0050", "VOO", "TLT", "IEF", "GLD", "VIX", "MOVE", "TWDUSD"]
    etfs = {s: load_raw(s) for s in etf_symbols}
    fx   = etfs.get("TWDUSD", pd.DataFrame())

    # FRED
    fred_dir = DATA_DIR / "raw" / "fred"
    fred_files = list(fred_dir.glob("*.parquet")) if fred_dir.exists() else []

    # 收集統計
    asset_stats = [per_asset_stats(df, sym) for sym, df in etfs.items()]
    fx_check    = verify_fx_calculation(etfs, fx)

    # 組報告
    lines = []
    w = lines.append

    w("# P1 Data Quality Report — TAA Track 1")
    w("")
    w(f"**日期**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"**資料下載範圍**: {DATA_FETCH_START} ~ {DATA_FETCH_END}")
    w("")

    # --- Part 1: 每支資產統計 ---
    w("## 1. 每支資產資料統計")
    w("")
    w("| Symbol | Status | Rows | 日期範圍 | 覆蓋率 | 極端日(>20%) | 日均報酬% | 日報酬 std% |")
    w("|---|---|---|---|---|---|---|---|")
    for s in asset_stats:
        if s["status"] != "OK":
            w(f"| {s['symbol']} | **{s['status']}** | {s.get('rows', 0)} | - | - | - | - | - |")
        else:
            w(f"| {s['symbol']} | ✅ OK | {s['rows']} | "
              f"{s['date_min']} ~ {s['date_max']} | "
              f"{s['coverage_pct']}% | {s['n_extreme_days']} | "
              f"{s['return_mean_pct']} | {s['return_std_pct']} |")
    w("")

    # --- Part 2: FX 計算驗證 ---
    w("## 2. 匯率計算驗證（Design §5.2 TLT 2022 sanity check）")
    w("")
    if fx_check.get("status") == "OK":
        w(f"- **2022 TLT USD 報酬**: {fx_check['tlt_usd_return']}%")
        w(f"- **2022 TWD/USD 匯率變化**: {fx_check['fx_change']}% (正值 = 台幣貶值)")
        w(f"- **2022 TLT 台幣計價報酬**: {fx_check['tlt_twd_return']}%")
        w(f"- 預期：USD 約 -31%，若台幣貶值 10%，台幣計價約 -23%")
        w("")
        twd_ret = fx_check["tlt_twd_return"]
        usd_ret = fx_check["tlt_usd_return"]
        if twd_ret > usd_ret:  # 台幣報酬 > USD 報酬 = 台幣貶值緩衝了 USD 下跌
            w("- **驗證結果**: ✅ 匯率處理正確（台幣計價損失 < USD 計價損失）")
        else:
            w("- **驗證結果**: ⚠️ 異常：台幣計價反而更差，請檢查 fx direction")
    else:
        w(f"- 狀態：{fx_check['status']}")
    w("")

    # --- Part 3: FRED 宏觀因子 ---
    w("## 3. FRED 宏觀因子")
    w("")
    if fred_files:
        w(f"成功下載 **{len(fred_files)}** 個系列：")
        w("")
        for fpath in sorted(fred_files):
            df = pd.read_parquet(fpath)
            name = fpath.stem
            if not df.empty:
                w(f"- `{name}`: {len(df)} rows, "
                  f"{df.index.min().strftime('%Y-%m-%d')} ~ "
                  f"{df.index.max().strftime('%Y-%m-%d')}")
    else:
        w("⚠️ 無 FRED 資料（FRED_API_KEY 未設或下載失敗）")
    w("")

    # --- Part 4: P1 Deliverable 檢查清單 ---
    w("## 4. P1 Deliverable 完整性（Design §13 P1 → P2 gate）")
    w("")
    required_symbols = ["0050", "VOO", "TLT", "IEF", "GLD", "TWDUSD", "VIX"]
    all_ok = True
    for sym in required_symbols:
        found = any(s["symbol"] == sym and s["status"] == "OK" for s in asset_stats)
        check = "✅" if found else "❌"
        w(f"- {check} {sym}")
        if not found:
            all_ok = False

    fred_ok = len(fred_files) >= 5
    w(f"- {'✅' if fred_ok else '❌'} FRED (>= 5 個系列) — 實際 {len(fred_files)}")

    fx_ok = fx_check.get("status") == "OK"
    w(f"- {'✅' if fx_ok else '❌'} FX 計算驗證")
    w("")

    if all_ok and fred_ok and fx_ok:
        w("### ✅ P1 → P2 GATE: **PASS**")
        w("可以進 Phase 2 特徵工程")
    else:
        w("### ❌ P1 → P2 GATE: **FAIL**")
        w("需要補齊缺失資料才能進 Phase 2")
    w("")

    # Save
    outpath = REPORTS_DIR / "P1_data_quality_report.md"
    outpath.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report saved: %s", outpath)

    return outpath


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
    )
    build_report()
