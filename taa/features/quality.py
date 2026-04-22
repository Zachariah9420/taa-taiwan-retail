# -*- coding: utf-8 -*-
"""
quality.py — P2 特徵工程品質報告

產出：
  1. 特徵覆蓋率、缺失率、極端值
  2. Walk-forward 三段樣本（Warmup/Test/Hold-out）的每段統計
  3. 特徵間相關性（避免多重共線性超標）
  4. P2 → P3 gate 判決
"""
from __future__ import annotations
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from taa.config import (
    REPORTS_DIR, WARMUP_START, WARMUP_END,
    TEST_START, TEST_END, HOLDOUT_START, HOLDOUT_END,
)

logger = logging.getLogger(__name__)


def summarize_feature_stats(feats: pd.DataFrame) -> pd.DataFrame:
    """每個特徵：覆蓋率、mean、std、min、max、inf 個數"""
    stats = pd.DataFrame(index=feats.columns)
    stats["coverage_pct"] = feats.notna().mean() * 100
    stats["mean"]         = feats.mean()
    stats["std"]          = feats.std()
    stats["min"]          = feats.min()
    stats["max"]          = feats.max()
    stats["n_inf"]        = np.isinf(feats).sum()
    return stats


def summarize_by_period(feats: pd.DataFrame) -> pd.DataFrame:
    """三段樣本的覆蓋率與 row count。"""
    periods = [
        ("Warmup",  WARMUP_START,  WARMUP_END),
        ("Test",    TEST_START,    TEST_END),
        ("Hold-out",HOLDOUT_START, HOLDOUT_END),
    ]
    rows = []
    for name, s, e in periods:
        mask = (feats.index >= s) & (feats.index <= e)
        sub = feats.loc[mask]
        rows.append({
            "period": name,
            "range":  f"{s} ~ {e}",
            "n_rows": len(sub),
            "avg_coverage_pct": round(float(sub.notna().mean().mean() * 100), 2),
            "n_all_nan_rows":   int(sub.isna().all(axis=1).sum()),
        })
    return pd.DataFrame(rows)


def check_correlations(feats: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """
    找出高度共線性 feature 對（corr > threshold）。
    共線 > 0.95 暗示冗餘，可被 SHAP 篩選去除。
    """
    clean = feats.dropna(how="any").copy()
    if len(clean) < 100:
        return pd.DataFrame(columns=["feature_1", "feature_2", "corr"])

    corr = clean.corr()
    # 只看上三角，避免重複
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    corr_upper = corr.where(mask)
    high = corr_upper.stack()
    high = high[high.abs() >= threshold]
    return pd.DataFrame({
        "feature_1": [i[0] for i in high.index],
        "feature_2": [i[1] for i in high.index],
        "corr":      high.values.round(3),
    }).sort_values("corr", ascending=False)


def build_p2_quality_report(
    daily_features:   pd.DataFrame,
    monthly_features: pd.DataFrame,
    monthly_returns:  pd.DataFrame,
    monthly_forward:  pd.DataFrame,
) -> Path:
    """產出 P2 deliverable md report。"""
    logger.info("Building P2 Quality Report...")

    lines = []
    w = lines.append

    w("# P2 Feature Engineering Quality Report — TAA Track 1")
    w("")
    w(f"**日期**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    w(f"**Daily feature matrix**: {daily_features.shape[0]} rows × {daily_features.shape[1]} features")
    w(f"**Monthly feature matrix**: {monthly_features.shape[0]} months × {monthly_features.shape[1]} features")
    w("")

    # ── 1. 特徵總覽 ──
    w("## 1. 特徵組成（Design §5.3 鎖定 61 特徵）")
    w("")
    # 分類統計
    cats = {
        "動量 (1M/3M/12M)":        [c for c in monthly_features.columns if c.startswith("mom_")],
        "相對動量 12M":            [c for c in monthly_features.columns if c.startswith("rel_mom_")],
        "趨勢 10M MA":             [c for c in monthly_features.columns if c.startswith("trend_")],
        "波動 (20d/60d/252d)":     [c for c in monthly_features.columns if c.startswith("vol_")],
        "Vol of Vol":              [c for c in monthly_features.columns if c.startswith("vov_")],
        "宏觀共用":                 [c for c in monthly_features.columns if c.startswith("macro_")],
        "跨資產共用":              [c for c in monthly_features.columns if c.startswith("xa_")],
    }
    w("| 類別 | 個數 | 範例 |")
    w("|---|---|---|")
    total = 0
    for cat, cols in cats.items():
        n = len(cols)
        total += n
        sample = cols[0] if cols else "—"
        w(f"| {cat} | {n} | `{sample}` |")
    w(f"| **合計** | **{total}** | — |")
    w("")
    if total == 61:
        w("✅ 61 個特徵完整，符合 design §5.3 規格")
    else:
        w(f"⚠️ 特徵數 {total} ≠ 61，請檢查 engineer.py")
    w("")

    # ── 2. 三段樣本統計 ──
    w("## 2. Walk-forward 三段樣本統計")
    w("")
    period_df = summarize_by_period(monthly_features)
    w("| 樣本段 | 日期範圍 | 月數 | 平均覆蓋率 | 全 NaN row 數 |")
    w("|---|---|---|---|---|")
    for _, r in period_df.iterrows():
        w(f"| {r['period']} | {r['range']} | {r['n_rows']} | "
          f"{r['avg_coverage_pct']}% | {r['n_all_nan_rows']} |")
    w("")

    test_months = int(period_df.loc[period_df["period"] == "Test", "n_rows"].values[0])
    holdout_months = int(period_df.loc[period_df["period"] == "Hold-out", "n_rows"].values[0])

    # ── 3. 覆蓋率 Top/Bottom ──
    w("## 3. 特徵覆蓋率 Top/Bottom")
    w("")
    stats = summarize_feature_stats(monthly_features)
    bottom5 = stats.nsmallest(5, "coverage_pct")
    top5    = stats.nlargest(5, "coverage_pct")

    w("### Lowest 5 覆蓋率（最可能是 lookback window 限制）")
    w("")
    w("| 特徵 | 覆蓋率 | mean | std | min | max |")
    w("|---|---|---|---|---|---|")
    for idx, r in bottom5.iterrows():
        w(f"| {idx} | {r['coverage_pct']:.1f}% | "
          f"{r['mean']:.4f} | {r['std']:.4f} | {r['min']:.4f} | {r['max']:.4f} |")
    w("")
    w("### Highest 5 覆蓋率")
    w("")
    w("| 特徵 | 覆蓋率 | mean | std |")
    w("|---|---|---|---|")
    for idx, r in top5.iterrows():
        w(f"| {idx} | {r['coverage_pct']:.1f}% | {r['mean']:.4f} | {r['std']:.4f} |")
    w("")

    # Inf check
    inf_cols = stats[stats["n_inf"] > 0]
    if len(inf_cols) > 0:
        w("### ⚠️ 含 inf 值的特徵")
        w("")
        for idx, r in inf_cols.iterrows():
            w(f"- `{idx}`: {int(r['n_inf'])} inf values")
        w("")
    else:
        w("### ✅ 無 inf 值")
        w("")

    # ── 4. 共線性檢查 ──
    w("## 4. 高共線性特徵對（|corr| > 0.95）")
    w("")
    high_corr = check_correlations(monthly_features, threshold=0.95)
    if len(high_corr) == 0:
        w("✅ 無 |corr| > 0.95 的特徵對（SHAP 篩選可自由運作）")
    else:
        w(f"⚠️ 找到 {len(high_corr)} 對高相關（SHAP 應篩掉冗餘）：")
        w("")
        w("| Feature 1 | Feature 2 | Corr |")
        w("|---|---|---|")
        for _, r in high_corr.head(15).iterrows():
            w(f"| `{r['feature_1']}` | `{r['feature_2']}` | {r['corr']:.3f} |")
        if len(high_corr) > 15:
            w(f"| ... ({len(high_corr) - 15} more) | | |")
    w("")

    # ── 5. Monthly forward returns ──
    w("## 5. Monthly Forward Returns（P4 ML 的預測目標）")
    w("")
    fwd_clean = monthly_forward.dropna()
    if len(fwd_clean) > 0:
        w("| Asset | N months | 平均月報酬 | std | min | max |")
        w("|---|---|---|---|---|---|")
        for asset in monthly_forward.columns:
            s = monthly_forward[asset].dropna()
            if len(s) > 0:
                w(f"| {asset} | {len(s)} | "
                  f"{s.mean()*100:+.2f}% | {s.std()*100:.2f}% | "
                  f"{s.min()*100:+.1f}% | {s.max()*100:+.1f}% |")
    w("")

    # ── 6. P2 → P3 Gate 判決 ──
    w("## 6. P2 → P3 Gate 判決（Design §13）")
    w("")
    checks = [
        ("61 特徵全部產出",                  total == 61),
        ("無 inf 值",                        len(inf_cols) == 0),
        ("Test 月數 >= 80（Design 預期 96）", test_months >= 80),
        ("Hold-out 月數 >= 20（預期 27）",    holdout_months >= 20),
        ("特徵覆蓋率整體 >= 80%",            stats["coverage_pct"].mean() >= 80),
    ]
    all_pass = all(c[1] for c in checks)
    for name, ok in checks:
        mark = "✅" if ok else "❌"
        w(f"- {mark} {name}")
    w("")
    if all_pass:
        w("### ✅ P2 → P3 GATE: **PASS**")
        w("可進 Phase 3 Simple MA Baseline")
    else:
        w("### ❌ P2 → P3 GATE: **FAIL**")
        w("需修正後重跑")
    w("")

    outpath = REPORTS_DIR / "P2_feature_quality_report.md"
    outpath.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Report saved: %s", outpath)
    return outpath
