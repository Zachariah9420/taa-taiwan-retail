# TAA Taiwan Retail — Track 1

**Multi-Asset ETF Tactical Asset Allocation for Taiwan Retail Investors**

Pre-commit 紀律下的誠實量化研究。承接 [the-0050-project](https://github.com/Zachariah9420/the-0050-project)（v3 結案）之後，Track 1 測試 **多資產 TAA 配置策略**能否超越被動 benchmark。

---

## TL;DR

**結論：Track 1 Test Period FAIL**

- **Path A** Meb Faber GTAA-5：Test 2016-2023 Sharpe 0.54、年化 3.78%、MaxDD 7.22% — 防禦性策略在 0050 大牛市時過度保守
- **Path B** LightGBM + MVO：Test Sharpe −0.12、年化 −0.79%、MaxDD 28.62% — **ML 零邊際貢獻**，全面輸 Path A
- **100% 0050 B&H** 同期：年化 +14.73%、Sharpe 0.82 — 仍是最優
- Hold-out 2024-2026 Path A Sharpe 1.76（規避 2022 型回撤有價值）— 但依 pre-commit Test 為主要判斷依據

**→ Null hypothesis「TAA = 0050」在 2016-2023 條件下未被拒絕。繼續維持 0050 Buy&Hold。**

失敗結論嚴格限定在：2016-2026 台股牛市異常期 + 6-asset universe + 台灣散戶執行條件 + LightGBM+MVO 特定組合。**不推論 TAA 普世無效**。

---

## 為什麼做這個研究

承接 v3 結案（["我花九天建了一套台股量化交易系統，然後它誠實地告訴我：買 0050 就好"](https://github.com/Zachariah9420/the-0050-project)）的學習：

v3 的十層 Alpha 死亡模型指出五個被觸發的失敗層：執行摩擦、Universe 相關性、波動承受度、訊號處理、部位調節。

**Track 1 TAA 是新假設**，期望在結構上緩解這五層：
- 月頻 rebalance → 執行摩擦可控
- 股/債/黃金低相關 → 避開 universe 高相關問題
- 多資產分散 → 降低 MaxDD
- 不依賴複雜訊號處理
- 位置即策略 → 無休眠問題

**但「假設緩解」不等於「證明打敗 benchmark」。** 這份 repo 就是驗證過程。

---

## 研究結果摘要

### Test Period (2016-2023)

| 策略 | 年化 | Sharpe | MaxDD | Calmar |
|---|---|---|---|---|
| **100% 0050 B&H** | **+14.73%** | **0.82** | 29.19% | 0.50 |
| 60/40 (0050/TLT) | +8.35% | 0.64 | 26.78% | 0.31 |
| Equal-weight 6-asset | +5.87% | 0.76 | 10.02% | 0.59 |
| **Path A GTAA-5** | +3.78% | 0.54 | **7.22%** | 0.52 |
| **Path B ML-MVO** | **−0.79%** | **−0.12** | 28.62% | −0.03 |

### Hold-out Period (2024-2026)

| 策略 | 年化 | Sharpe | MaxDD | Calmar |
|---|---|---|---|---|
| 100% 0050 B&H | +45.15% | 1.72 | 16.24% | 2.78 |
| Equal-weight 6-asset | +18.65% | **1.98** | 5.71% | 3.27 |
| **Path A GTAA-5** | +18.28% | 1.76 | **5.62%** | 3.25 |
| Path B ML-MVO | +15.97% | 1.00 | 17.75% | 0.90 |
| 60/40 (0050/TLT) | +26.17% | 1.58 | 9.78% | 2.68 |

**Hold-out 驗證了 Path A 的「低 MaxDD 防禦性」價值**（5.62% vs 0050 的 16.24%），但 **0050 絕對報酬仍優越**。Design §8 以 Test period 為主要判斷，故仍 FAIL。

---

## 三大核心學習

### 1. 執行摩擦層確實可以被結構性解決

v3 每筆交易被 0.885% 摩擦吃光 alpha。Track 1 月頻 ETF 交易年化 ~2.5%，alpha 有空間。**這是 v3 最大教訓的正確應用**。

### 2. 但「強 benchmark regime」是 TAA 的致命弱點

2016-2023 台股 0050 年化 +14.7%、2024 後 +45%。TAA 的防禦配置（現金+債券）在大牛市必然落後。這不是方法問題，是 regime 選擇問題。

### 3. ML 在小樣本下對配置問題幾乎無邊際貢獻

127 個訓練月 × 固定超參數 × 每個資產獨立訓練 → LightGBM 預測 std 太低、方向錯誤時連 Meb Faber 的 10-month MA 都打不贏。**Design §6.1 的 falsification 機制正確觸發**：ML 輸 MA，推薦 MA。

---

## Repo 導覽

### 研究報告

| 文件 | 內容 |
|---|---|
| [`docs/Track1_TAA_PreCommit_Design_v1.2.docx`](docs/) | Pre-commit locked design doc |
| [`output/reports/P1_data_quality_report.md`](output/reports/) | 資料層驗證（含 fx glitch + 0050 split 修復 audit）|
| [`output/reports/P2_feature_quality_report.md`](output/reports/) | 61 特徵工程品質報告 |
| [`output/reports/P3_baseline_ma_report.md`](output/reports/) | Path A GTAA-5 結果 |
| [`output/reports/P4_ml_mvo_report.md`](output/reports/) | Path B LightGBM+MVO 結果 |
| [`output/reports/P5_final_verdict.md`](output/reports/) | **最終 verdict + 完整 Pass/Fail + 失敗範圍聲明** |

### 程式碼

```
taa/
├── config.py                # Design 規格全部鎖進這裡
├── collector/               # P1 資料管道
│   ├── fetch_etfs.py        # yfinance ETFs + VIX + MOVE + FX
│   ├── fetch_0050.py        # 0050.TW (audit: 原 FinMind 需付費)
│   └── fetch_macro.py       # FRED 宏觀因子
├── features/                # P2 特徵工程
│   ├── panel.py             # TWD-denom master panel + fx glitch fix + split detect
│   ├── engineer.py          # 61 features
│   ├── monthly.py           # monthly resample + forward returns
│   └── quality.py           # P2 quality report
├── backtest/                # P3/P4 回測
│   ├── simulator.py         # 共用月頻 portfolio simulator + TC
│   ├── stats.py             # Sharpe / MaxDD / Calmar / 勝月率 / 換手率
│   ├── benchmarks.py        # 100% 0050 / 60/40 / Equal-weight
│   ├── baseline_ma.py       # Path A: Meb Faber 10-month MA
│   └── ml_mvo.py            # Path B: LightGBM + cvxpy MVO
└── quality/
    └── report.py            # P1 quality report

scripts/
├── p1_build_data.py         # Phase 1 entry
├── p2_build_features.py     # Phase 2 entry
├── p3_run_baseline.py       # Phase 3 entry (Path A)
├── p4_run_ml_mvo.py         # Phase 4 entry (Path B)
└── p5_final_verdict.py      # Phase 5 entry (最終判決)
```

---

## 重現實驗

```bash
# 1. 安裝
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. 設定 .env（FRED + FinMind token）
cp .env.example .env  # 然後填入實際 key

# 3. 跑完整 pipeline
python scripts/p1_build_data.py          # ~30 秒，下載全部原始資料
python scripts/p2_build_features.py      # ~5 秒，產出 61 特徵
python scripts/p3_run_baseline.py        # ~5 秒，Path A
python scripts/p4_run_ml_mvo.py          # ~2 分鐘，Path B（LightGBM walk-forward）
python scripts/p5_final_verdict.py       # ~5 秒，綜合判決
```

全部 reports 會輸出到 `output/reports/`。

---

## Pre-commit 紀律實證

本研究沿用 v3 培養的紀律：
- Design 鎖定前，三方 review（Claude + Codex + 外部 subagent）
- 每個 Phase 有明確 Gate（P1→P2、P2→P3、P3→P4）
- 中途發現 bug 可修，但不修改 design 規格
- 不因為看到結果漂亮就放寬門檻
- 失敗結論嚴格限定範圍，不過度概括

**本 round 的「只允許一個優化方向」實踐**：
- 僅允許 data source 實作替代（FinMind 付費改 yfinance、ISM PMI 停更改 INDPRO）
- 其他一切（universe / 61 特徵 / 雙軌比較 / pass/fail 門檻 / hold-out 期間）全部按 design v1.2 跑完

---

## 我的下一步

Track 1 正式結案。Track 2/3/4 的 design 還在作者手上，會另外開 repo。

**當前投資建議（給自己）**：**維持 100% 0050 Buy&Hold**。

**未來可能的 Round 2 方向（記錄不執行）**：
- Regime-conditional TAA：只在 VIX > 25 或 yield curve inverted 啟動防禦
- 更長樣本（含 2000/2008 熊市）驗證 GTAA 歷史價值
- 降低 ML 角色 → 只做 regime binary classification

---

## License

CC BY 4.0，同 v3 專案。

**免責聲明**：本 repo 記錄的是誠實失敗的研究結果，不構成任何投資建議。Past performance does not guarantee future results.

---

**作者**：Zachariah Liu
**結案日**：2026-04-22
**設計文件**：Track 1 TAA Pre-Commit Design v1.2
