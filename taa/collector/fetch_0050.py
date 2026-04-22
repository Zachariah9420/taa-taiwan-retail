# -*- coding: utf-8 -*-
"""
fetch_0050.py — 0050 還原股價抓取

2026-04-22 實作備註（audit trail）：
  原 design §5.1 指定 FinMind 為 0050 來源。實測發現 FinMind 的
  TaiwanStockPriceAdj dataset 需付費會員才能抓取，free tier 回 400
  「Please update your user level」。

  改用 yfinance `0050.TW`：
    - Close    = 名目收盤價
    - Adj Close = 已扣除股息的還原股價（等效於 FinMind Adj）
  這是業界標準、完全免費、與 VOO/TLT/IEF/GLD 同一來源，資料一致性更佳。

  策略邏輯與原設計 100% 一致（僅實作細節調整），不違反 pre-commit ban list。
  保留 fetch_0050_finmind.py 作為歷史證據。
"""
from __future__ import annotations
import logging
from typing import Optional

import pandas as pd
import yfinance as yf

from taa.config import DATA_DIR, DATA_FETCH_START, DATA_FETCH_END

logger = logging.getLogger(__name__)


def fetch_0050(start: str = DATA_FETCH_START,
               end:   str = DATA_FETCH_END,
               save:  bool = True) -> Optional[pd.DataFrame]:
    """yfinance 0050.TW → adj_close 即還原價。"""
    logger.info("=== Fetching 0050 from yfinance (0050.TW) ===")
    try:
        df = yf.download("0050.TW", start=start, end=end,
                         progress=False, auto_adjust=False, threads=False)
        if df is None or df.empty:
            logger.error("  0050.TW: empty response")
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index)
        df = df.rename(columns={"Open": "open", "High": "high", "Low": "low",
                                "Close": "close", "Adj Close": "adj_close",
                                "Volume": "volume"})
        df["symbol"] = "0050"

        logger.info("  0050: %d rows (%s ~ %s)",
                    len(df),
                    df.index.min().strftime("%Y-%m-%d"),
                    df.index.max().strftime("%Y-%m-%d"))

        if save:
            raw_dir = DATA_DIR / "raw"
            raw_dir.mkdir(parents=True, exist_ok=True)
            outpath = raw_dir / "0050.parquet"
            df.to_parquet(outpath)
            logger.info("  → saved %s", outpath.name)
        return df

    except Exception as e:
        logger.error("0050.TW fetch failed: %s", e, exc_info=True)
        return None


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
    )
    fetch_0050()
