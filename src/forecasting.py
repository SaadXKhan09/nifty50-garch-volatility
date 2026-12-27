"""Leak-free out-of-sample volatility forecasting, ML benchmarks, and evaluation."""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd
from arch import arch_model
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.garch_models import MODEL_SPECS, ModelSpec


def expanding_garch_forecast(
    returns: pd.Series,
    train_end_idx: int,
    spec: ModelSpec,
    dist: str = "skewt",
    mean: str = "Constant",
    refit_every: int = 21,
) -> pd.DataFrame:
    """Generate leak-free 1-step-ahead forecasts using an expanding window.

    Refits the model every ``refit_every`` trading days (~monthly) using ONLY
    observations strictly prior to each forecast block, then rolls the
    conditional mean/variance equation forward day by day with no look-ahead.

    Returns a DataFrame indexed by the out-of-sample dates containing:
    - ``mean``: 1-step-ahead conditional mean forecast
    - ``var``: 1-step-ahead conditional variance forecast (daily %^2)
    - ``vol``: 1-step-ahead conditional volatility forecast (daily %)
    - ``dof``: fitted tail degrees of freedom (``nu`` or ``eta``, NaN for normal)
    - ``skew``: fitted skewness parameter (``lambda``, NaN if not skewt)
    """
    r = returns.dropna()
    n = len(r)
    test_dates = r.index[train_end_idx:]

    mean_fc = np.empty(len(test_dates), dtype=float)
    var_fc = np.empty(len(test_dates), dtype=float)
    dof_arr = np.full(len(test_dates), np.nan, dtype=float)
    skew_arr = np.full(len(test_dates), np.nan, dtype=float)

    am = arch_model(
        r,
        mean=mean,
        vol=spec.vol,
        p=spec.p,
        o=spec.o,
        q=spec.q,
        dist=dist,
        rescale=False,
    )

    for block_start in range(train_end_idx, n, refit_every):
        block_end = min(block_start + refit_every, n)
        # Fit strictly on observations [0, block_start) -> no look-ahead bias
        res = am.fit(last_obs=block_start, disp="off", show_warning=False)

        # In arch, forecast(start=block_start - 1) produces 1-step-ahead
        # forecast for index block_start made at time block_start - 1!
        fcast = res.forecast(horizon=1, start=block_start - 1, reindex=False)

        # Slice strictly the predictions targeting [block_start, block_end)
        n_block = block_end - block_start
        m_vals = fcast.mean["h.1"].iloc[:n_block].to_numpy(dtype=float)
        v_vals = fcast.variance["h.1"].iloc[:n_block].to_numpy(dtype=float)

        out_start = block_start - train_end_idx
        out_end = out_start + n_block
        mean_fc[out_start:out_end] = m_vals
        var_fc[out_start:out_end] = np.maximum(v_vals, 1e-6)

        dof_val = res.params.get("nu", res.params.get("eta", np.nan))
        skew_val = res.params.get("lambda", np.nan)
        dof_arr[out_start:out_end] = float(dof_val) if pd.notna(dof_val) else np.nan
        skew_arr[out_start:out_end] = float(skew_val) if pd.notna(skew_val) else np.nan

    return pd.DataFrame(
        {
            "mean": mean_fc,
            "var": var_fc,
            "vol": np.sqrt(var_fc),
            "dof": dof_arr,
            "skew": skew_arr,
        },
        index=test_dates,
    )


def build_ml_volatility_features(
    df: pd.DataFrame,
    train_mean: float,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Build strictly causal lagged volatility features (info through t-1 only).

    Target at date t is demeaned squared return ``e_t^2 = (r_t - train_mean)^2``
    so ML models share the exact same scale as GARCH variance forecasts.
    """
    r = df["log_ret_pct"]
    e = r - train_mean
    sq_e = e ** 2
    abs_e = e.abs()

    # Every feature is shifted by >= 1 day so predicting day t uses only <= t-1
    feat = pd.DataFrame(index=df.index)
    feat["lag1_sq_ret"] = sq_e.shift(1)
    feat["lag2_sq_ret"] = sq_e.shift(2)
    feat["lag1_abs_ret"] = abs_e.shift(1)
    feat["lag1_neg_sq"] = (sq_e * (e < 0).astype(float)).shift(1)  # leverage feature
    feat["roll5_var"] = sq_e.rolling(5).mean().shift(1)
    feat["roll21_var"] = sq_e.rolling(21).mean().shift(1)
    feat["roll63_var"] = sq_e.rolling(63).mean().shift(1)
    feat["roll5_abs"] = abs_e.rolling(5).mean().shift(1)
    feat["roll21_abs"] = abs_e.rolling(21).mean().shift(1)

    if "parkinson_var" in df.columns:
        pv = df["parkinson_var"]
        feat["lag1_park_var"] = pv.shift(1)
        feat["roll5_park_var"] = pv.rolling(5).mean().shift(1)
        feat["roll21_park_var"] = pv.rolling(21).mean().shift(1)

    target = sq_e.rename("target_sq_e")
    return feat, target


def fit_predict_ml_benchmarks(
    df: pd.DataFrame,
    train_end_date: pd.Timestamp,
    train_mean: float,
    min_var_floor: float = 0.05,
) -> Tuple[Dict[str, pd.Series], pd.Series]:
    """Train regularized Ridge and Random Forest strictly on train dates only."""
    features, target = build_ml_volatility_features(df, train_mean=train_mean)
    valid = features.notna().all(axis=1) & target.notna()
    X = features.loc[valid]
    y = target.loc[valid]

    train_mask = X.index <= train_end_date
    test_mask = X.index > train_end_date

    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_test = X.loc[test_mask]

    # 1. Ridge Regression with scaling fit strictly on training data
    ridge = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("model", Ridge(alpha=100.0)),
        ]
    )
    ridge.fit(X_train, y_train)
    ridge_pred = np.maximum(ridge.predict(X_test), min_var_floor)

    # 2. Regularized Random Forest (shallow depth + large leaf size for noisy variance)
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=30,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_pred = np.maximum(rf.predict(X_test), min_var_floor)

    importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)

    preds = {
        "Ridge (ML)": pd.Series(ridge_pred, index=X_test.index, name="Ridge (ML)"),
        "Random Forest (ML)": pd.Series(rf_pred, index=X_test.index, name="Random Forest (ML)"),
    }
    return preds, importance


def qlike_loss_series(actual_var: pd.Series, pred_var: pd.Series) -> pd.Series:
    """Element-wise Patton (2011) QLIKE loss: ln(h_t) + y_t / h_t (lower is better)."""
    y = np.asarray(actual_var, dtype=float)
    h = np.maximum(np.asarray(pred_var, dtype=float), 1e-8)
    return pd.Series(np.log(h) + y / h, index=actual_var.index)


def evaluate_variance_forecasts(
    actual_sq_e: pd.Series,
    actual_parkinson: pd.Series,
    forecasts: Dict[str, pd.Series],
) -> pd.DataFrame:
    """Evaluate all variance forecasts against both e_t^2 and Parkinson proxies."""
    rows = []
    for name, fcast in forecasts.items():
        aligned_idx = actual_sq_e.index.intersection(fcast.index)
        y_sq = actual_sq_e.loc[aligned_idx]
        y_pk = actual_parkinson.loc[aligned_idx]
        h = np.maximum(fcast.loc[aligned_idx], 1e-8)

        qlike_sq = float(qlike_loss_series(y_sq, h).mean())
        mse_sq = float(np.mean((y_sq - h) ** 2))
        rmse_sq = float(np.sqrt(mse_sq))
        mae_vol = float(np.mean(np.abs(np.sqrt(y_sq) - np.sqrt(h))))

        qlike_pk = float(qlike_loss_series(y_pk, h).mean())
        mse_pk = float(np.mean((y_pk - h) ** 2))

        rows.append(
            {
                "Model": name,
                "QLIKE (e^2)": round(qlike_sq, 4),
                "MSE (e^2)": round(mse_sq, 4),
                "RMSE (e^2)": round(rmse_sq, 4),
                "MAE Vol (%)": round(mae_vol, 4),
                "QLIKE (Parkinson)": round(qlike_pk, 4),
                "MSE (Parkinson)": round(mse_pk, 4),
                "Mean Fcst Var": round(float(h.mean()), 4),
            }
        )

    return pd.DataFrame(rows).sort_values("QLIKE (e^2)").reset_index(drop=True)


def diebold_mariano_test(
    loss_model: pd.Series,
    loss_benchmark: pd.Series,
    max_lag: int = 5,
) -> Tuple[float, float]:
    """Two-sided Diebold-Mariano test with Newey-West (HAC) variance estimator.

    Tests H0: E[loss_model - loss_benchmark] = 0.
    Negative DM stat means ``loss_model`` has LOWER loss than ``loss_benchmark``.
    """
    d = (loss_model - loss_benchmark).dropna().to_numpy(dtype=float)
    t_len = len(d)
    d_mean = d.mean()
    d_centered = d - d_mean

    # Bartlett-weighted Newey-West long-run variance
    gamma0 = float(np.dot(d_centered, d_centered) / t_len)
    lrv = gamma0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        cov = float(np.dot(d_centered[lag:], d_centered[:-lag]) / t_len)
        lrv += 2.0 * weight * cov

    if lrv <= 0:
        return np.nan, np.nan
    dm_stat = float(d_mean / np.sqrt(lrv / t_len))
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(dm_stat))))
    return dm_stat, pval


def dm_comparison_table(
    actual_var: pd.Series,
    forecasts: Dict[str, pd.Series],
    benchmark_name: str,
    max_lag: int = 5,
) -> pd.DataFrame:
    """Compare every model's QLIKE loss against a chosen benchmark via DM test."""
    bench_loss = qlike_loss_series(actual_var, forecasts[benchmark_name])
    rows = []
    for name, fcast in forecasts.items():
        if name == benchmark_name:
            continue
        loss = qlike_loss_series(actual_var, fcast)
        dm_stat, pval = diebold_mariano_test(loss, bench_loss, max_lag=max_lag)
        diff = float((loss - bench_loss).mean())
        verdict = (
            "Better (p<0.05)"
            if (pval < 0.05 and diff < 0)
            else ("Worse (p<0.05)" if (pval < 0.05 and diff > 0) else "No sig. diff")
        )
        rows.append(
            {
                "Model": name,
                "vs. Benchmark": benchmark_name,
                "Mean ΔQLIKE": round(diff, 4),
                "DM Stat": round(dm_stat, 3),
                "p-value": round(pval, 4),
                "Verdict (5%)": verdict,
            }
        )
    return pd.DataFrame(rows).sort_values("Mean ΔQLIKE").reset_index(drop=True)
