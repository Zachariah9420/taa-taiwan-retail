# -*- coding: utf-8 -*-
"""
P1 entry script — 一鍵建立 TAA Track 1 資料層

流程：
  1. 下載 ETFs + VIX + MOVE + FX（yfinance）
  2. 下載 0050 還原股價（FinMind）
  3. 下載宏觀因子（FRED）
  4. 產出 P1 data quality report

Usage:
    python scripts/p1_build_data.py
    python scripts/p1_build_data.py --skip-download  (只重做 quality report)
"""
from __future__ import annotations
import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
)

logger = logging.getLogger("p1_build_data")


def main():
    parser = argparse.ArgumentParser(description="P1: build TAA data layer")
    parser.add_argument("--skip-download", action="store_true",
                        help="skip fetchers, only rebuild quality report")
    parser.add_argument("--skip-etfs",  action="store_true")
    parser.add_argument("--skip-0050",  action="store_true")
    parser.add_argument("--skip-macro", action="store_true")
    args = parser.parse_args()

    if not args.skip_download:
        # 1. ETFs + VIX + MOVE + FX via yfinance
        if not args.skip_etfs:
            logger.info("\n" + "=" * 70)
            logger.info("STEP 1: yfinance ETFs + VIX + MOVE + FX")
            logger.info("=" * 70)
            from taa.collector.fetch_etfs import fetch_all as fetch_etfs_all
            fetch_etfs_all()

        # 2. 0050 via FinMind
        if not args.skip_0050:
            logger.info("\n" + "=" * 70)
            logger.info("STEP 2: 0050 via yfinance")
            logger.info("=" * 70)
            # 2026-04-22 audit trail：FinMind adjusted price 需付費會員，
            # 改用 yfinance 0050.TW (adj_close 即還原價)。詳見 fetch_0050.py docstring。
            from taa.collector.fetch_0050 import fetch_0050
            fetch_0050()

        # 3. FRED macro
        if not args.skip_macro:
            logger.info("\n" + "=" * 70)
            logger.info("STEP 3: FRED Macro")
            logger.info("=" * 70)
            from taa.collector.fetch_macro import fetch_all as fetch_fred_all
            fetch_fred_all()

    # 4. Quality report
    logger.info("\n" + "=" * 70)
    logger.info("STEP 4: Data Quality Report")
    logger.info("=" * 70)
    from taa.quality.report import build_report
    outpath = build_report()

    logger.info("\n" + "=" * 70)
    logger.info("P1 COMPLETE")
    logger.info("Report: %s", outpath)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
