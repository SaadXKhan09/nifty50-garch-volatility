"""GARCH-family model fitting, baselines, diagnostics, and news impact curves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from arch import arch_model
from arch.univariate.base import ARCHModelResult
from scipy import stats

from src.diagnostics import run_arch_lm_test, run_ljung_box


@dataclass(frozen=True)
class ModelSpec:
    """Specification for a GARCH-family conditional volatility model."""

    name: str
    vol: str
    p: int
    o: int
    q: int


MODEL_SPECS: Dict[str, ModelSpec] = {
    "GARCH(1,1)": ModelSpec("GARCH(1,1)", vol="GARCH", p=1, o=0, q=1),
    "GJR-GARCH(1,1)": ModelSpec("GJR-GARCH(1,1)", vol="GARCH", p=1, o=1, q=1),
    "EGARCH(1,1)": ModelSpec("EGARCH(1,1)", vol="EGARCH", p=1, o=1, q=1),
}

DISTRIBUTIONS = ["normal", "t", "skewt"]


def chronological_split(
    df: pd.DataFrame,
    train_ratio: float = 0.80,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a time-ordered DataFrame chronologically without shuffling."""
    if not 0.5 <= train_ratio <= 0.95:
        raise ValueError("train_ratio must be between 0.5 and 0.95.")
    ordered = df.sort_index()
    split_idx = int(len(ordered) * train_ratio)
    train = ordered.iloc[:split_idx].copy()
    test = ordered.iloc[split_idx:].copy()
    return train, test


def compute_historical_vol_baseline(
    train_returns: pd.Series,
    test_index: pd.DatetimeIndex,
) -> pd.Series:
    """Constant daily variance forecast estimated strictly from training returns."""
    train_var = float(np.var(train_returns.dropna(), ddof=1))
    return pd.Series(train_var, index=test_index, name="Hist_Const_Var")


def compute_ewma_variance(
    returns: pd.Series,
    lam: float = 0.94,
    init_window: Optional[int] = None,
) -> pd.Series:
    """Compute strictly causal RiskMetrics EWMA variance: h_t = lam*h_{t-1} + (1-lam)*e_{t-1}^2.

    Uses demeaned returns relative to the initial training slice (when provided)
    or zero mean (classic RiskMetrics convention).
    """
    r = returns.dropna()
    values = r.values.astype(float)
    n = len(values)
    ewma_var = np.empty(n, dtype=float)

    if init_window is not None and init_window > 1:
        init_var = float(np.var(values[:init_window], ddof=1))
        mean_est = float(np.mean(values[:init_window]))
    else:
        init_var = float(np.var(values[: min(30, n)], ddof=1))
        mean_est = 0.0

    # Variance at t uses only information available through t-1 (no look-ahead)
    ewma_var[0] = init_var
    for t in range(1, n):
        shock_sq = (values[t - 1] - mean_est) ** 2
        ewma_var[t] = lam * ewma_var[t - 1] + (1.0 - lam) * shock_sq

    return pd.Series(ewma_var, index=r.index, name=f"EWMA_{lam}_Var")


def fit_single_garch(
    returns: pd.Series,
    spec: ModelSpec,
    dist: str = "t",
    mean: str = "Constant",
) -> ARCHModelResult:
    """Fit a single GARCH-family model using Maximum Likelihood Estimation."""
    am = arch_model(
        returns.dropna(),
        mean=mean,
        vol=spec.vol,
        p=spec.p,
        o=spec.o,
        q=spec.q,
        dist=dist,
        rescale=False,  # Returns are already scaled by 100
    )
    return am.fit(disp="off", show_warning=False)


def compute_persistence_and_halflife(
    model_name: str,
    res: ARCHModelResult,
) -> Tuple[float, float]:
    """Compute volatility persistence and shock half-life (trading days)."""
    params = res.params
    if model_name == "GARCH(1,1)":
        persistence = float(params.get("alpha[1]", 0.0) + params.get("beta[1]", 0.0))
    elif model_name == "GJR-GARCH(1,1)":
        # Exact under symmetric innovations; standard reference value otherwise
        persistence = float(
            params.get("alpha[1]", 0.0)
            + params.get("beta[1]", 0.0)
            + 0.5 * params.get("gamma[1]", 0.0)
        )
    elif model_name == "EGARCH(1,1)":
        persistence = float(abs(params.get("beta[1]", 0.0)))
    else:
        persistence = np.nan

    if 0.0 < persistence < 1.0:
        half_life = float(np.log(0.5) / np.log(persistence))
    else:
        half_life = np.inf
    return persistence, half_life


def fit_garch_grid(
    train_returns: pd.Series,
    specs: Optional[Dict[str, ModelSpec]] = None,
    distributions: Optional[list[str]] = None,
    mean: str = "Constant",
) -> Tuple[Dict[Tuple[str, str], ARCHModelResult], pd.DataFrame]:
    """Fit all (model, distribution) combinations on training returns only."""
    use_specs = specs or MODEL_SPECS
    use_dists = distributions or DISTRIBUTIONS

    fitted: Dict[Tuple[str, str], ARCHModelResult] = {}
    rows = []

    for model_name, spec in use_specs.items():
        for dist in use_dists:
            res = fit_single_garch(train_returns, spec=spec, dist=dist, mean=mean)
            fitted[(model_name, dist)] = res
            persistence, half_life = compute_persistence_and_halflife(model_name, res)
            gamma = res.params.get("gamma[1]", np.nan)
            # arch names tail degrees of freedom 'nu' for Student-t and 'eta' for SkewStudent
            nu = res.params.get("nu", res.params.get("eta", np.nan))
            lam_skew = res.params.get("lambda", np.nan)

            rows.append(
                {
                    "Model": model_name,
                    "Dist": dist,
                    "Converged": bool(res.convergence_flag == 0),
                    "Log-Lik": round(float(res.loglikelihood), 2),
                    "AIC": round(float(res.aic), 2),
                    "BIC": round(float(res.bic), 2),
                    "omega": round(float(res.params.get("omega", np.nan)), 5),
                    "alpha[1]": round(float(res.params.get("alpha[1]", np.nan)), 4),
                    "gamma[1]": round(float(gamma), 4) if pd.notna(gamma) else np.nan,
                    "beta[1]": round(float(res.params.get("beta[1]", np.nan)), 4),
                    "nu (df)": round(float(nu), 2) if pd.notna(nu) else np.nan,
                    "lambda (skew)": round(float(lam_skew), 3) if pd.notna(lam_skew) else np.nan,
                    "Persistence": round(persistence, 4),
                    "Half-Life (d)": round(half_life, 1) if np.isfinite(half_life) else np.inf,
                }
            )

    summary_df = pd.DataFrame(rows).sort_values("BIC").reset_index(drop=True)
    return fitted, summary_df


def diagnose_standardized_residuals(
    model_label: str,
    res: ARCHModelResult,
    lags: tuple[int, ...] = (10, 20),
) -> dict:
    """Check whether standardized residuals z_t = e_t / sigma_t are clean white noise."""
    z = res.std_resid.dropna()
    lb_z = run_ljung_box(z, lags=lags, label=model_label)
    lb_z2 = run_ljung_box(z ** 2, lags=lags, label=model_label)
    arch_z = run_arch_lm_test(z, lags=(10,))

    row = {
        "Model": model_label,
        "Mean(z)": round(float(z.mean()), 4),
        "Std(z)": round(float(z.std(ddof=1)), 4),
        "Skew(z)": round(float(stats.skew(z, bias=False)), 3),
        "Ex.Kurt(z)": round(float(stats.kurtosis(z, fisher=True, bias=False)), 3),
        "LB(z,10) p": round(float(lb_z.loc[lb_z["Lag"] == 10, "p-value"].iloc[0]), 4),
        "LB(z^2,10) p": round(float(lb_z2.loc[lb_z2["Lag"] == 10, "p-value"].iloc[0]), 4),
        "LB(z^2,20) p": round(float(lb_z2.loc[lb_z2["Lag"] == 20, "p-value"].iloc[0]), 4),
        "ARCH-LM(10) p": round(float(arch_z["LM p-value"].iloc[0]), 4),
    }
    row["Clean Vol (5%)"] = (
        "PASS" if (row["LB(z^2,10) p"] >= 0.05 and row["ARCH-LM(10) p"] >= 0.05) else "CHECK"
    )
    return row


def compute_news_impact_curve(
    model_name: str,
    res: ARCHModelResult,
    shocks: np.ndarray,
    base_var: float,
) -> np.ndarray:
    """Evaluate 1-step-ahead conditional variance given shock e_{t-1} at baseline variance.

    Follows the exact ``arch`` library parameterizations:
    - GARCH(1,1):     h_t = omega + alpha * e^2 + beta * h_{t-1}
    - GJR-GARCH(1,1): h_t = omega + (alpha + gamma * I[e<0]) * e^2 + beta * h_{t-1}
    - EGARCH(1,1):    ln(h_t) = omega + alpha * (|z| - sqrt(2/pi)) + gamma * z + beta * ln(h_{t-1})
    """
    params = res.params
    omega = float(params["omega"])
    alpha = float(params["alpha[1]"])
    beta = float(params["beta[1]"])
    gamma = float(params.get("gamma[1]", 0.0))

    if model_name == "GARCH(1,1)":
        return omega + alpha * (shocks ** 2) + beta * base_var
    if model_name == "GJR-GARCH(1,1)":
        indicator = (shocks < 0).astype(float)
        return omega + (alpha + gamma * indicator) * (shocks ** 2) + beta * base_var
    if model_name == "EGARCH(1,1)":
        z = shocks / np.sqrt(base_var)
        # arch uses E[|z|] = sqrt(2/pi) for EGARCH centering regardless of dist
        expected_abs_z = np.sqrt(2.0 / np.pi)
        log_var = omega + alpha * (np.abs(z) - expected_abs_z) + gamma * z + beta * np.log(base_var)
        return np.exp(log_var)
    raise ValueError(f"Unsupported model_name: {model_name}")
