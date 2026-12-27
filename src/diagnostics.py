"""Reusable statistical pre-tests and residual diagnostics for GARCH modeling."""

from __future__ import annotations

import warnings
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import InterpolationWarning, adfuller, kpss


def run_adf_test(
    series: pd.Series,
    name: str = "Series",
    regression: str = "c",
) -> dict:
    """Run the Augmented Dickey-Fuller (ADF) unit-root test.

    H0: Series has a unit root (NON-stationary).
    H1: Series is stationary.
    Rejecting H0 (p < 0.05) indicates stationarity.
    """
    clean = pd.Series(series).dropna()
    stat, pval, used_lag, n_obs, crit, _ = adfuller(clean, regression=regression, autolag="AIC")
    return {
        "Series": name,
        "Test": f"ADF ({regression})",
        "Statistic": round(float(stat), 4),
        "p-value": float(pval),
        "Lags Used": int(used_lag),
        "Obs": int(n_obs),
        "5% Crit": round(float(crit["5%"]), 4),
        "Reject H0 (5%)": bool(pval < 0.05),
        "Conclusion": "Stationary" if pval < 0.05 else "Non-stationary",
    }


def run_kpss_test(
    series: pd.Series,
    name: str = "Series",
    regression: str = "c",
) -> dict:
    """Run the KPSS stationarity test.

    H0: Series IS stationary (around a constant 'c' or linear trend 'ct').
    H1: Series has a unit root (NON-stationary).
    Failing to reject H0 (p >= 0.05) supports stationarity.
    Note: statsmodels clips KPSS p-values to the range [0.01, 0.10].
    """
    clean = pd.Series(series).dropna()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InterpolationWarning)
        stat, pval, n_lags, crit = kpss(clean, regression=regression, nlags="auto")

    pval_note = (
        "<= 0.01" if pval <= 0.01 else (">= 0.10" if pval >= 0.10 else f"{pval:.4f}")
    )
    return {
        "Series": name,
        "Test": f"KPSS ({regression})",
        "Statistic": round(float(stat), 4),
        "p-value": float(pval),
        "p-value Note": pval_note,
        "Lags Used": int(n_lags),
        "Obs": int(len(clean)),
        "5% Crit": round(float(crit["5%"]), 4),
        "Reject H0 (5%)": bool(pval < 0.05),
        "Conclusion": "Non-stationary" if pval < 0.05 else "Stationary",
    }


def stationarity_summary(price_series: pd.Series, return_series: pd.Series) -> pd.DataFrame:
    """Compare stationarity of raw prices vs. daily log returns using ADF + KPSS."""
    results = [
        run_adf_test(price_series, name="Close Price", regression="c"),
        run_adf_test(price_series, name="Close Price", regression="ct"),
        run_kpss_test(price_series, name="Close Price", regression="ct"),
        run_adf_test(return_series, name="Log Return (%)", regression="c"),
        run_kpss_test(return_series, name="Log Return (%)", regression="c"),
    ]
    df = pd.DataFrame(results)
    if "p-value Note" not in df.columns:
        df["p-value Note"] = ""
    df["p-value Display"] = np.where(
        df["Test"].str.startswith("KPSS"),
        df["p-value Note"].fillna(""),
        df["p-value"].map(lambda x: f"{x:.2e}" if x < 0.001 else f"{x:.4f}"),
    )
    cols = ["Series", "Test", "Statistic", "5% Crit", "p-value Display", "Lags Used", "Conclusion"]
    return df[cols].rename(columns={"p-value Display": "p-value"})


def run_ljung_box(
    series: pd.Series,
    lags: Iterable[int] = (5, 10, 20),
    label: str = "Series",
    model_df: int = 0,
) -> pd.DataFrame:
    """Run Ljung-Box Q-test for serial correlation at multiple lags.

    H0: No autocorrelation up to lag k.
    H1: Significant autocorrelation exists up to lag k.
    """
    clean = pd.Series(series).dropna()
    lag_list = list(lags)
    lb = acorr_ljungbox(clean, lags=lag_list, model_df=model_df, return_df=True)
    out = pd.DataFrame(
        {
            "Series": label,
            "Lag": lb.index.astype(int),
            "LB-Q Stat": lb["lb_stat"].round(3).values,
            "p-value": lb["lb_pvalue"].values,
            "Autocorrelation (5%)": np.where(lb["lb_pvalue"] < 0.05, "Yes (Reject H0)", "No"),
        }
    )
    return out


def run_arch_lm_test(
    residuals: pd.Series,
    lags: Iterable[int] = (5, 10, 20),
) -> pd.DataFrame:
    """Run Engle's ARCH-LM test for conditional heteroskedasticity.

    H0: No ARCH effects (constant variance / homoskedastic).
    H1: ARCH effects exist (time-varying volatility -> GARCH justified).
    """
    clean = pd.Series(residuals).dropna()
    rows = []
    for lag in lags:
        lm_stat, lm_pval, f_stat, f_pval = het_arch(clean, nlags=lag)
        rows.append(
            {
                "Lag": int(lag),
                "LM Stat": round(float(lm_stat), 3),
                "LM p-value": float(lm_pval),
                "F Stat": round(float(f_stat), 3),
                "F p-value": float(f_pval),
                "ARCH Effect (5%)": "Yes (Reject H0)" if lm_pval < 0.05 else "No",
            }
        )
    return pd.DataFrame(rows)


def compare_mean_equations(
    returns: pd.Series,
    orders: Optional[Iterable[tuple[int, int, int]]] = None,
) -> pd.DataFrame:
    """Compare simple ARMA(p, 0, q) mean equations via AIC and BIC."""
    clean = pd.Series(returns).dropna()
    if orders is None:
        orders = [(0, 0, 0), (1, 0, 0), (0, 0, 1), (1, 0, 1), (2, 0, 0)]

    rows = []
    for order in orders:
        p, d, q = order
        label = "Constant Mean" if (p == 0 and q == 0) else f"ARMA({p},{q})"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ARIMA(clean, order=order).fit()
        rows.append(
            {
                "Model": label,
                "Order": str(order),
                "Log-Lik": round(float(fit.llf), 2),
                "AIC": round(float(fit.aic), 2),
                "BIC": round(float(fit.bic), 2),
            }
        )
    return pd.DataFrame(rows).sort_values("BIC").reset_index(drop=True)
