# -*- coding: utf-8 -*-
"""
fetch_0050_finmind.py — 從 FinMind 抓 0050 還原股價

為什麼不用 yfinance 抓 0050.TW？
  FinMind 有官方還原股價 API（內建股息/股利回溯），比 yfinance 乾淨。
  Design §5.1 明確指定 FinMind 為 0050 來源。
"""
from __future__ import annotations
import logging
from typing import Optional

import pandas as pd
import requests

from taa.config import DATA_DIR, DATA_FETCH_START, DATA_FETCH_END, FINMIND_TOKEN

logger = logging.getLogger(__name__)

FM_URL = "https://api.finmindtrade.com/api/v4/data"


def fetch_0050(start: str = DATA_FETCH_START,
               end:   str = DATA_FETCH_END,
               save:  bool = True) -> Optional[pd.DataFrame]:
    """FinMind TaiwanStockPriceAdj 還原股價。"""
    logger.info("=== Fetching 0050 from FinMind ===")

    if not FINMIND_TOKEN:
        logger.error("FINMIND_TOKEN 未設定，請在 .env 填入")
        return None

    params = {
        "dataset":    "TaiwanStockPriceAdj",
        "data_id":    "0050",
        "start_date": start,
        "end_date":   end,
        "token":      FINMIND_TOKEN,
    }

    try:
        resp = requests.get(FM_URL, params=params, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("status") != 200:
            logger.error("FinMind error: %s", payload.get("msg", payload))
            return None
        data = payload.get("data", [])
        if not data:
            logger.error("FinMind 回空")
            return None

        df = pd.DataFrame(data)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        # 標準化欄位
        rename_map = {"max": "high", "min": "low", "Trading_Volume": "volume"}
        df = df.rename(columns=rename_map)
        needed = ["open", "high", "low", "close", "volume"]
        df = df[[c for c in needed if c in df.columns]]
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
        logger.error("FinMind fetch failed: %s", e, exc_info=True)
        return None


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
    )
    fetch_0050()
