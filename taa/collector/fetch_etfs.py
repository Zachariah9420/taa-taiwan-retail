# -*- coding: utf-8 -*-
"""
fetch_etfs.py — 用 yfinance 下載美股 ETFs + VIX + MOVE + TWD/USD

0050 用獨立 FinMind 管道抓（見 fetch_0050_finmind.py）。
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import yfinance as yf

from taa.config import DATA_DIR, DATA_FETCH_START, DATA_FETCH_END

logger = logging.getLogger(__name__)

# yfinance ticker → 本地欄位名
YF_TICKERS = {
    "VOO":    "VOO",
    "TLT":    "TLT",
    "IEF":    "IEF",
    "GLD":    "GLD",
    "VIX":    "^VIX",
    "MOVE":   "^MOVE",
    "TWDUSD": "TWD=X",     # 1 USD = N TWD（注意：yfinance 這是 USD→TWD，值 ~30）
}


def fetch_one(symbol: str, yf_ticker: str,
              start: str, end: str) -> Optional[pd.DataFrame]:
    """抓一個 ticker 的 OHLCV。回傳 DataFrame with date index + OHLCV cols。"""
    try:
        df = yf.download(
            yf_ticker, start=start, end=end,
            progress=False, auto_adjust=False,
            threads=False,
        )
        if df is None or df.empty:
            logger.warning("  %s (%s): empty", symbol, yf_ticker)
            return None
        # yfinance 有時回 MultiIndex cols，壓扁
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index)
        # 標準化欄位名
        df = df.rename(columns={"Open": "open", "High": "high", "Low": "low",
                                "Close": "close", "Adj Close": "adj_close",
                                "Volume": "volume"})
        df["symbol"] = symbol
        logger.info("  %s (%s): %d rows (%s ~ %s)",
                    symbol, yf_ticker, len(df),
                    df.index.min().strftime("%Y-%m-%d"),
                    df.index.max().strftime("%Y-%m-%d"))
        return df
    except Exception as e:
        logger.error("  %s (%s) failed: %s", symbol, yf_ticker, e)
        return None


def fetch_all(start: str = DATA_FETCH_START,
              end:   str = DATA_FETCH_END,
              save:  bool = True) -> Dict[str, pd.DataFrame]:
    """
    抓所有 yfinance tickers。回傳 {symbol: df}。
    若 save=True，存到 DATA_DIR/raw/{symbol}.parquet
    """
    logger.info("=== Fetching ETFs + VIX + MOVE + FX from yfinance ===")
    logger.info("    Range: %s ~ %s", start, end)

    results: Dict[str, pd.DataFrame] = {}
    raw_dir = DATA_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for symbol, ticker in YF_TICKERS.items():
        df = fetch_one(symbol, ticker, start, end)
        if df is not None:
            results[symbol] = df
            if save:
                outpath = raw_dir / f"{symbol}.parquet"
                df.to_parquet(outpath)
                logger.info("    → saved %s", outpath.name)

    logger.info("=== yfinance fetch done: %d/%d succeeded ===",
                len(results), len(YF_TICKERS))
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
    )
    fetch_all()
