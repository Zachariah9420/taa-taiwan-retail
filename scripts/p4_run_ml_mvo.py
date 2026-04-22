# -*- coding: utf-8 -*-
"""
P4 entry — Path B: LightGBM + MVO
"""
from __future__ import annotations
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s %(name)s  %(message)s",
)
logger = logging.getLogger("p4_ml_mvo")

_SEP = "=" * 70


def _fmt_pct(x):   return f"{x*100:+.2f}%"
def _fmt_ratio(x): return f"{x:.2f}"


def main():
    from taa.config import (
        DATA_DIR, REPORTS_DIR, TEST_START, HOLDOUT_START, HOLDOUT_END,
        WEIGHT_CAPS, LAMBDA_BASE, LAMBDA_DEFENSIVE, TRAIN_WINDOW_MONTHS,
    )
    from taa.backtest.ml_mvo import run_path_b_ml_mvo
    from taa.backtest.stats import compute_stats, win_vs_benchmark_rate

    logger.info(_SEP)
    logger.info("P4: Path B — LightGBM + MVO")
    logger.info(_SEP)

    proc = DATA_DIR / "processed"
    feats = pd.read_parquet(proc / "features_monthly.parquet")
    forward = pd.read_parquet(proc / "forward_returns_monthly.parquet")
    monthly_ret = pd.read_parquet(proc / "returns_monthly.parquet")

    logger.info("Loaded: features %s, forward %s, returns %s",
                feats.shape, forward.shape, monthly_ret.shape)

    # Run P4
    path_b_eq, path_b_w, path_b_diag, pred = run_path_b_ml_mvo(
        features_monthly=feats,
        forward_returns=forward,
        monthly_returns=monthly_ret,
        weight_caps=WEIGHT_CAPS,
        train_window=TRAIN_WINDOW_MONTHS,
    )

    # Load P3 + benchmarks equity curves
    eq_dir = DATA_DIR / "processed" / "equity_curves"
    path_a_eq = pd.read_parquet(eq_dir / "Path_A_GTAA-5.parquet")["equity"]
    bench_0050 = pd.read_parquet(eq_dir / "100pct_0050_B&H.parquet")["equity"]
    bench_6040 = pd.read_parquet(eq_dir / "60_40_(0050_TLT).parquet")["equity"]
    bench_eqw = pd.read_parquet(eq_dir / "Equal-weight_6-asset.parquet")["equity"]

    all_strategies = {
        "Path B ML-MVO":        {"equity": path_b_eq, "diag": path_b_diag},
        "Path A GTAA-5":         {"equity": path_a_eq, "diag": None},
        "100% 0050 B&H":         {"equity": bench_0050, "diag": None},
        "60/40 (0050/TLT)":      {"equity": bench_6040, "diag": None},
        "Equal-weight 6-asset":  {"equity": bench_eqw, "diag": None},
    }

    def slice_period(d, start, end=None):
        mask = d.index >= start
        if end:
            mask &= d.index <= end
        return d.loc[mask]

    segments = {
        "Full":     (path_b_eq.index.min(), path_b_eq.index.max()),
        "Test":     (TEST_START, "2023-12-31"),
        "Hold-out": (HOLDOUT_START, HOLDOUT_END),
    }

    # Report
    lines = []
    w = lines.append
    w("# P4 ML-MVO Report — Path B: LightGBM + Mean-Variance Optimization")
    w("")
    w(f"**日期**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w("**設計參照**: docs/Track1_TAA_PreCommit_Design_v1.2.md §6.3")
    w("")

    w("## Path B 架構回顧")
    w("")
    w("### Step 1：LightGBM walk-forward regression")
    w(f"- Training window: {TRAIN_WINDOW_MONTHS} months rolling")
    w(f"- Per-asset model（每個資產單獨訓練，用該資產相關特徵 + shared macro/xa）")
    w("- Features: 61 原始（P2 輸出）")
    w("- 固定超參數（避免 Optuna 多重檢定放大）")
    w("")
    w("### Step 2：Mean-Variance Optimization")
    w(f"- Weight caps: {WEIGHT_CAPS}")
    w(f"- Lambda base: {LAMBDA_BASE}")
    w(f"- Lambda defensive: {LAMBDA_DEFENSIVE}（E[r]<1% TWD 定存時觸發）")
    w("")

    # Per-period stats
    for seg_name, (s, e) in segments.items():
        w(f"## {seg_name} Period ({s} ~ {e or 'latest'})")
        w("")
        w("| 策略 | 年化 | Sharpe | MaxDD | Calmar | 勝月率 | 總報酬 | 最差年 |")
        w("|---|---|---|---|---|---|---|---|")
        for name, data in all_strategies.items():
            eq_slice = slice_period(data["equity"], s, e)
            diag_slice = slice_period(data["diag"], s, e) if data.get("diag") is not None else None
            if len(eq_slice) < 2:
                continue
            st = compute_stats(eq_slice, diag_slice)
            w(f"| {name} | {_fmt_pct(st.annual_return)} | "
              f"{_fmt_ratio(st.sharpe)} | {_fmt_pct(-st.max_drawdown)} | "
              f"{_fmt_ratio(st.calmar)} | {_fmt_pct(st.win_month_rate)} | "
              f"{_fmt_pct(st.total_return)} | "
              f"{_fmt_pct(st.worst_year)} |")
        w("")

    # Path B 勝月率 vs benchmarks
    w("## Path B vs Benchmarks — 勝月率")
    w("")
    w("| Benchmark | Full | Test | Hold-out |")
    w("|---|---|---|---|")
    for bench_name in ["Path A GTAA-5", "100% 0050 B&H", "60/40 (0050/TLT)", "Equal-weight 6-asset"]:
        row = [bench_name]
        for seg_name, (s, e) in segments.items():
            pb = slice_period(path_b_eq, s, e)
            be = slice_period(all_strategies[bench_name]["equity"], s, e)
            rate = win_vs_benchmark_rate(pb, be)
            row.append(_fmt_pct(rate))
        w("| " + " | ".join(row) + " |")
    w("")

    # 平均權重 diagnostics
    w("## Path B Weight Diagnostics")
    w("")
    avg_w = path_b_w.mean()
    w("### 平均權重分配（全期）")
    w("")
    w("| Asset | Avg Weight |")
    w("|---|---|")
    for asset in path_b_w.columns:
        w(f"| {asset} | {avg_w[asset]*100:.1f}% |")
    w("")

    # CASH 平均比例
    cash_avg = avg_w.get("CASH", 0) * 100
    w(f"- **CASH 平均占比**: {cash_avg:.1f}%")
    w("")

    # Predicted returns 統計
    w("## Predictions 統計（Path B ML 預測）")
    w("")
    w("| Asset | 預測月均值 | 預測月 std | 實際月均值（對應期間）|")
    w("|---|---|---|---|")
    pred_mean = pred.mean()
    pred_std = pred.std()
    for asset in pred.columns:
        actual = monthly_ret.loc[pred.index, asset].mean() if asset in monthly_ret.columns else 0
        w(f"| {asset} | {pred_mean[asset]*100:+.2f}% | "
          f"{pred_std[asset]*100:.2f}% | {actual*100:+.2f}% |")
    w("")

    # ── Design §8 Pass/Fail ──
    w("## Design §8 Pass/Fail 判決（Path B）")
    w("")
    test_stats = compute_stats(
        slice_period(path_b_eq, TEST_START, "2023-12-31"),
        slice_period(path_b_diag, TEST_START, "2023-12-31"),
    )
    full_stats = compute_stats(path_b_eq, path_b_diag)

    # vs 60/40 benchmark annual
    bench_6040_full = compute_stats(slice_period(bench_6040, TEST_START, "2023-12-31"))
    bench_0050_full = compute_stats(slice_period(bench_0050, TEST_START, "2023-12-31"))

    pass_checks = [
        ("年化 >= 60/40 + 2pp",
         test_stats.annual_return >= bench_6040_full.annual_return + 0.02,
         f"{test_stats.annual_return*100:.1f}% vs {bench_6040_full.annual_return*100:.1f}% + 2pp"),
        ("Sharpe >= 1.2", test_stats.sharpe >= 1.2, f"{test_stats.sharpe:.2f}"),
        ("MaxDD <= 25%", test_stats.max_drawdown <= 0.25, f"{test_stats.max_drawdown*100:.1f}%"),
        ("勝月率 vs 60/40 >= 52%",
         win_vs_benchmark_rate(slice_period(path_b_eq, TEST_START, "2023-12-31"),
                               slice_period(bench_6040, TEST_START, "2023-12-31")) >= 0.52,
         f"{win_vs_benchmark_rate(slice_period(path_b_eq, TEST_START, '2023-12-31'), slice_period(bench_6040, TEST_START, '2023-12-31'))*100:.1f}%"),
        ("Calmar >= 1.0", test_stats.calmar >= 1.0, f"{test_stats.calmar:.2f}"),
    ]
    pass_count = sum(1 for _, ok, _ in pass_checks if ok)
    for name, ok, val in pass_checks:
        mark = "✅" if ok else "❌"
        w(f"- {mark} {name}: {val}")
    w("")

    # ── Fail triggers ──
    w("## Design §8.3 Fail Triggers")
    w("")
    fail_checks = [
        ("年化 < 60/40", test_stats.annual_return < bench_6040_full.annual_return,
         f"{test_stats.annual_return*100:.1f}% vs 60/40 {bench_6040_full.annual_return*100:.1f}%"),
        ("Sharpe < 1.0", test_stats.sharpe < 1.0, f"{test_stats.sharpe:.2f}"),
        ("MaxDD > 25%", test_stats.max_drawdown > 0.25, f"{test_stats.max_drawdown*100:.1f}%"),
        ("任何單一年度虧損 > 15%", test_stats.worst_year < -0.15, f"{test_stats.worst_year*100:.1f}%"),
    ]
    for name, triggered, val in fail_checks:
        mark = "⚠️" if triggered else "✅"
        w(f"- {mark} {name}: {val}")
    w("")

    # ── Path B vs Path A 比較（最關鍵）──
    path_a_test = compute_stats(slice_period(path_a_eq, TEST_START, "2023-12-31"))
    w("## 🎯 Path B vs Path A 決定性比較")
    w("")
    w("Design §6.1 關鍵聲明：**若 Path B (ML) 輸給 Path A (MA)，ML 無邊際貢獻，推薦 MA baseline**")
    w("")
    w("| 指標 | Path A GTAA-5 | Path B ML-MVO | B > A? |")
    w("|---|---|---|---|")
    def cmp(a, b, higher_better=True):
        if higher_better:
            return "✅ YES" if b > a else "❌ NO"
        else:
            return "✅ YES" if b < a else "❌ NO"

    w(f"| 年化 (Test) | {path_a_test.annual_return*100:.2f}% | "
      f"{test_stats.annual_return*100:.2f}% | "
      f"{cmp(path_a_test.annual_return, test_stats.annual_return)} |")
    w(f"| Sharpe (Test) | {path_a_test.sharpe:.2f} | {test_stats.sharpe:.2f} | "
      f"{cmp(path_a_test.sharpe, test_stats.sharpe)} |")
    w(f"| MaxDD (Test) | {path_a_test.max_drawdown*100:.2f}% | "
      f"{test_stats.max_drawdown*100:.2f}% | "
      f"{cmp(path_a_test.max_drawdown, test_stats.max_drawdown, higher_better=False)} |")
    w(f"| Calmar (Test) | {path_a_test.calmar:.2f} | {test_stats.calmar:.2f} | "
      f"{cmp(path_a_test.calmar, test_stats.calmar)} |")
    w("")
    b_wins = int(test_stats.sharpe > path_a_test.sharpe) \
           + int(test_stats.annual_return > path_a_test.annual_return) \
           + int(test_stats.calmar > path_a_test.calmar)
    w(f"**Path B 贏 Path A 的指標數：{b_wins} / 3 (Sharpe/Annual/Calmar)**")
    w("")
    if b_wins >= 2:
        w("→ **ML 有邊際貢獻**，在 P5 會推薦 Path B")
    else:
        w("→ **ML 無邊際貢獻**，Design §6.1 要求：P5 會推薦 Path A MA baseline")
    w("")

    outpath = REPORTS_DIR / "P4_ml_mvo_report.md"
    outpath.write_text("\n".join(lines), encoding="utf-8")

    # Save for P5
    eq_dir = DATA_DIR / "processed" / "equity_curves"
    path_b_eq.to_frame("equity").to_parquet(eq_dir / "Path_B_ML-MVO.parquet")
    path_b_w.to_parquet(eq_dir / "path_b_weights.parquet")
    path_b_diag.to_parquet(eq_dir / "path_b_diag.parquet")
    pred.to_parquet(eq_dir / "path_b_predictions.parquet")

    logger.info(_SEP)
    logger.info("P4 COMPLETE")
    logger.info("Report: %s", outpath)
    logger.info(_SEP)


if __name__ == "__main__":
    main()
