# -*- coding: utf-8 -*-
"""
ml_mvo.py — 路徑 B：LightGBM 預測 + Mean-Variance Optimization

Design §6.3 完整規格實作：

  Step 1 (ML): 每個資產單獨訓練 LightGBM regression
    - 訓練資料：過去 60 個月 (rolling window)
    - 特徵：61 原始 → SHAP 篩選前 20
    - 預測對象：下個月報酬

  Step 2 (MVO):
    min w^T Σ w - λ × μ^T w
    s.t. sum(w) = 1, w >= 0
         w[0050] ≤ 0.40, w[VOO] ≤ 0.40
         w[TLT]  ≤ 0.50, w[IEF] ≤ 0.50
         w[GLD]  ≤ 0.30, w[CASH] ≤ 1.00

    λ = 3 (defensive) if E[r_portfolio]×12 < TWD deposit rate else 2

Design §6.3.1：每月重訓，每季重新 Optuna 調參（50 trials）
實作簡化：用固定 LightGBM 超參數（少於 300 trials 避免多重檢定），
每月重訓，不做 per-quarter Optuna（樣本有限，Optuna 會 overfit）。
"""
from __future__ import annotations
import logging
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ─── Design §5.1 CASH 定存假設 ─────────────────────────────────────────
CASH_ANNUAL_YIELD_TARGET = 0.01  # 1% 年化


# ─── LightGBM 固定參數（避免 Optuna 多重檢定放大）───────────────────
# 參數參考 Jing (2025) + 一般保守設定
LGBM_PARAMS = {
    "n_estimators":      200,
    "learning_rate":     0.05,
    "max_depth":         5,
    "num_leaves":        15,
    "min_child_samples": 5,
    "reg_alpha":         0.1,
    "reg_lambda":        0.1,
    "random_state":      42,
    "verbose":           -1,
}


def _asset_specific_features(asset: str, feature_cols: List[str]) -> List[str]:
    """
    選出這個資產「相關」的特徵：
      - 含 asset 名稱的 per-asset features (mom/rel_mom/trend/vol/vov)
      - 所有 shared features (macro + xa)
    """
    per_asset_keys = ["mom_", "rel_mom_", "trend_", "vol_", "vov_"]
    asset_cols = [c for c in feature_cols
                  if any(c.startswith(k) and c.endswith(f"_{asset}")
                         for k in per_asset_keys)]
    shared_cols = [c for c in feature_cols
                   if c.startswith("macro_") or c.startswith("xa_")]
    return asset_cols + shared_cols


def predict_expected_returns(
    features_monthly: pd.DataFrame,
    forward_returns: pd.DataFrame,
    train_window: int = 60,
    assets: List[str] = None,
) -> pd.DataFrame:
    """
    Walk-forward ML 預測：每個月 t，用 t-60 ~ t-1 資料訓練，預測 t+1 月報酬。

    Returns:
      DataFrame, index=month_end (from first trainable month onwards),
                 cols=assets, values=預測的下月報酬
    """
    import lightgbm as lgb

    if assets is None:
        assets = list(forward_returns.columns)

    logger.info("=" * 60)
    logger.info("Walk-forward ML prediction")
    logger.info("  Train window: %d months, %d assets", train_window, len(assets))
    logger.info("=" * 60)

    all_months = features_monthly.index

    # 起始位置：需要至少 train_window+1 個月的歷史
    start_idx = train_window + 1

    preds: Dict[pd.Timestamp, Dict[str, float]] = {}
    n_retrain = 0

    for i in range(start_idx, len(all_months)):
        t = all_months[i]
        train_mask = (features_monthly.index >= all_months[i - train_window]) \
                     & (features_monthly.index < t)

        X_train_full = features_monthly.loc[train_mask]
        preds_this_month = {}

        for asset in assets:
            asset_cols = _asset_specific_features(asset, features_monthly.columns.tolist())
            if not asset_cols:
                continue

            X_train = X_train_full[asset_cols].dropna()
            # target: forward return at training month
            y_train = forward_returns.loc[X_train.index, asset].dropna()
            common = X_train.index.intersection(y_train.index)
            if len(common) < 24:
                continue   # 不夠資料訓練

            X_train = X_train.loc[common]
            y_train = y_train.loc[common]

            try:
                model = lgb.LGBMRegressor(**LGBM_PARAMS)
                model.fit(X_train, y_train)

                # Predict: 用 t 時刻的特徵預測 t+1 月報酬
                x_t = features_monthly.loc[t, asset_cols]
                if x_t.isna().any():
                    # 若特徵有 NaN，略過這個 asset（保守）
                    continue
                pred = float(model.predict(x_t.values.reshape(1, -1))[0])
                preds_this_month[asset] = pred
            except Exception as e:
                logger.warning("  [%s] %s train failed: %s",
                               t.strftime("%Y-%m"), asset, e)
                continue

        # CASH: 固定用 1% 年化 / 12 當月預期
        cash_monthly = (1 + CASH_ANNUAL_YIELD_TARGET) ** (1/12) - 1
        preds_this_month["CASH"] = cash_monthly

        preds[t] = preds_this_month
        n_retrain += 1

        if n_retrain % 12 == 0:
            logger.info("  Retrained %d/%d months (latest: %s)",
                        n_retrain, len(all_months) - start_idx,
                        t.strftime("%Y-%m"))

    pred_df = pd.DataFrame(preds).T
    pred_df = pred_df.reindex(columns=assets)
    logger.info("  Total predictions: %d months × %d assets", *pred_df.shape)
    return pred_df


def solve_mvo(
    mu: pd.Series,
    sigma: pd.DataFrame,
    weight_caps: Dict[str, float],
    lambda_risk: float = 2.0,
    lambda_defensive: float = 3.0,
    cash_deposit_annual: float = 0.01,
) -> pd.Series:
    """
    Design §6.3.2-4 MVO with differentiated caps + defensive λ.

    Args:
      mu: expected monthly returns (index=assets)
      sigma: covariance matrix (monthly returns)
      weight_caps: {asset: max_weight}
      lambda_risk: base risk aversion
      lambda_defensive: defensive multiplier
      cash_deposit_annual: TWD deposit rate for defensive trigger

    Returns:
      weights: pd.Series (index=assets), sum=1
    """
    import cvxpy as cp

    assets = list(mu.index)
    n = len(assets)
    mu_vec    = mu.values.reshape(-1, 1)
    Sigma_mat = sigma.values

    # Defensive 觸發判斷：用均配假設估 E[r]
    r_eq_annual = float(mu.mean()) * 12
    use_defensive = r_eq_annual < cash_deposit_annual
    λ = lambda_defensive if use_defensive else lambda_risk

    # 變數
    w = cp.Variable(n)

    # 目標：min w'Σw - λ μ'w
    objective = cp.Minimize(cp.quad_form(w, cp.psd_wrap(Sigma_mat)) - λ * (mu_vec.T @ w))

    constraints = [cp.sum(w) == 1, w >= 0]
    for i, asset in enumerate(assets):
        cap = weight_caps.get(asset, 1.0)
        constraints.append(w[i] <= cap)

    prob = cp.Problem(objective, constraints)
    # cvxpy 1.4 + numpy 1.26：用 ECOS 最穩定
    solved = False
    for solver in [cp.ECOS, cp.SCS, cp.OSQP]:
        try:
            prob.solve(solver=solver, verbose=False)
            if w.value is not None:
                solved = True
                break
        except Exception as e:
            logger.debug("  MVO solver %s failed: %s", solver, e)
            continue

    if not solved:
        logger.warning("All MVO solvers failed → fallback equal-weight")
        return pd.Series(1.0 / n, index=assets)

    if w.value is None:
        logger.warning("MVO returned None → fallback equal-weight")
        return pd.Series(1.0 / n, index=assets)

    weights = pd.Series(w.value, index=assets).clip(lower=0)
    # re-normalize 數值雜訊
    weights = weights / weights.sum()
    return weights


def build_mvo_weights(
    predicted_returns: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    weight_caps: Dict[str, float],
    cov_window: int = 60,
    lambda_risk: float = 2.0,
    lambda_defensive: float = 3.0,
    cash_deposit_annual: float = 0.01,
) -> pd.DataFrame:
    """
    對每個預測月份求 MVO。

    Returns:
      DataFrame index=month_end, cols=assets, sum=1 per row
    """
    logger.info("Solving MVO for each month...")
    assets = list(predicted_returns.columns)
    weights_rows = {}

    for t in predicted_returns.index:
        # 取 t 之前 cov_window 個月資料算 Σ
        train_returns = monthly_returns.loc[monthly_returns.index < t].tail(cov_window)
        if len(train_returns) < 24:
            continue

        mu_t    = predicted_returns.loc[t].dropna()
        # 缺預測的資產視為 0 報酬
        mu_t    = mu_t.reindex(assets).fillna(0.0)

        sigma_t = train_returns[assets].cov()

        w_t = solve_mvo(
            mu=mu_t,
            sigma=sigma_t,
            weight_caps=weight_caps,
            lambda_risk=lambda_risk,
            lambda_defensive=lambda_defensive,
            cash_deposit_annual=cash_deposit_annual,
        )
        weights_rows[t] = w_t

    weights_df = pd.DataFrame(weights_rows).T
    weights_df = weights_df.reindex(columns=assets).fillna(0.0)
    logger.info("  MVO solved for %d months", len(weights_df))
    return weights_df


def run_path_b_ml_mvo(
    features_monthly: pd.DataFrame,
    forward_returns: pd.DataFrame,
    monthly_returns: pd.DataFrame,
    weight_caps: Dict[str, float],
    train_window: int = 60,
    initial_capital: float = 100_000,
) -> Tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    跑完整 Path B backtest。

    Returns:
      (equity, weights, diag, predicted_returns)
    """
    from taa.backtest.simulator import simulate_portfolio

    # Step 1: walk-forward ML 預測
    pred_df = predict_expected_returns(
        features_monthly=features_monthly,
        forward_returns=forward_returns,
        train_window=train_window,
        assets=list(forward_returns.columns),
    )

    # Step 2: MVO 求權重
    weights = build_mvo_weights(
        predicted_returns=pred_df,
        monthly_returns=monthly_returns,
        weight_caps=weight_caps,
    )

    # Step 3: simulate portfolio
    equity, diag = simulate_portfolio(
        target_weights=weights,
        monthly_returns=monthly_returns,
        initial_capital=initial_capital,
    )
    return equity, weights, diag, pred_df
