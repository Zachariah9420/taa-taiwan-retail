# -*- coding: utf-8 -*-
"""
fetch_macro.py — 從 FRED 抓宏觀因子

Design §5.1 指定宏觀因子：unemployment, CPI, yield curve, ISM PMI, credit spread
Design §11.4 要求 FRED 延遲 lag 3 月避免 look-ahead
本程式只負責下載 raw；lag 處理留在特徵層（P2）處理，因為 raw 要保留 as-is 以便 audit
"""
from __future__ import annotations
import logging
from typing import Dict, Optional

import pandas as pd
import requests

from taa.config import (
    DATA_DIR, DATA_FETCH_START, DATA_FETCH_END,
    FRED_API_KEY, FRED_SERIES,
)

logger = logging.getLogger(__name__)

FRED_URL = "https://api.stlouisfed.org/fred/series/observations"


def fetch_one_series(series_id: str, name: str,
                     start: str, end: str) -> Optional[pd.DataFrame]:
    """抓一個 FRED 系列。回傳 date-indexed DataFrame with value column."""
    params = {
        "series_id":        series_id,
        "api_key":          FRED_API_KEY,
        "file_type":        "json",
        "observation_start": start,
        "observation_end":   end,
    }
    try:
        resp = requests.get(FRED_URL, params=params, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        obs = payload.get("observations", [])
        if not obs:
            logger.warning("  %s (%s): no observations", series_id, name)
            return None
        df = pd.DataFrame(obs)
        df["date"]  = pd.to_datetime(df["date"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df[["date", "value"]].dropna(subset=["value"])
        df = df.set_index("date").sort_index()
        df.columns = [name]
        logger.info("  %s (%s): %d rows (%s ~ %s)",
                    series_id, name, len(df),
                    df.index.min().strftime("%Y-%m-%d"),
                    df.index.max().strftime("%Y-%m-%d"))
        return df
    except Exception as e:
        logger.error("  %s failed: %s", series_id, e)
        return None


def fetch_all(start: str = DATA_FETCH_START,
              end:   str = DATA_FETCH_END,
              save:  bool = True) -> Dict[str, pd.DataFrame]:
    """抓 FRED_SERIES 全系列。"""
    logger.info("=== Fetching macro factors from FRED ===")
    logger.info("    Range: %s ~ %s", start, end)

    if not FRED_API_KEY:
        logger.error("FRED_API_KEY 未設定，中斷")
        return {}

    results: Dict[str, pd.DataFrame] = {}
    raw_dir = DATA_DIR / "raw" / "fred"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for series_id, name in FRED_SERIES.items():
        df = fetch_one_series(series_id, name, start, end)
        if df is not None:
            results[name] = df
            if save:
                outpath = raw_dir / f"{series_id}_{name}.parquet"
                df.to_parquet(outpath)

    logger.info("=== FRED fetch done: %d/%d succeeded ===",
                len(results), len(FRED_SERIES))
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
    )
    fetch_all()
