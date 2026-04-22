# -*- coding: utf-8 -*-
"""
P2 entry script — 一鍵建立特徵工程層

流程：
  1. Panel builder: daily TWD-denominated prices + macro + fx
  2. Feature engineer: 61 features on daily grid
  3. Monthly sampler: resample to month-end + compute forward returns
  4. Save all to parquet for P3/P4 consumption
  5. Produce P2 quality report

Usage:
    python scripts/p2_build_features.py
"""
from __future__ import annotations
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
logger = logging.getLogger("p2_build_features")


def main():
    from taa.config import DATA_DIR
    from taa.features.panel import build_full_panel
    from taa.features.engineer import compute_all_features
    from taa.features.monthly import build_monthly_panel
    from taa.features.quality import build_p2_quality_report

    logger.info("\n" + "=" * 70)
    logger.info("P2 PIPELINE START")
    logger.info("=" * 70)

    # Step 1: daily panel
    panels = build_full_panel()
    if not panels:
        logger.error("Panel build failed")
        sys.exit(1)

    # Step 2: daily features
    daily_feats = compute_all_features(
        panels["prices"], panels["macro"], panels["fx"],
    )

    # Step 3: monthly panel
    monthly = build_monthly_panel(daily_feats, panels["prices"])

    # Step 4: save parquet
    proc_dir = DATA_DIR / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)

    daily_feats.to_parquet(proc_dir / "features_daily.parquet")
    monthly["features"].to_parquet(proc_dir / "features_monthly.parquet")
    monthly["prices"].to_parquet(proc_dir / "prices_monthly.parquet")
    monthly["returns"].to_parquet(proc_dir / "returns_monthly.parquet")
    monthly["forward"].to_parquet(proc_dir / "forward_returns_monthly.parquet")
    panels["prices"].to_parquet(proc_dir / "prices_daily.parquet")
    panels["macro"].to_parquet(proc_dir / "macro_daily.parquet")
    logger.info("Saved %d parquet files to %s",
                7, proc_dir)

    # Step 5: quality report
    report_path = build_p2_quality_report(
        daily_features=daily_feats,
        monthly_features=monthly["features"],
        monthly_returns=monthly["returns"],
        monthly_forward=monthly["forward"],
    )

    logger.info("\n" + "=" * 70)
    logger.info("P2 PIPELINE COMPLETE")
    logger.info("Report: %s", report_path)
    logger.info("Processed data: %s", proc_dir)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
