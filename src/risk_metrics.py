"""Value at Risk (VaR), Expected Shortfall (ES), and formal backtesting tests."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd
from arch.univariate.distribution import Normal, SkewStudent, StudentsT
from scipy import stats


_DIST_MAP = {
    "normal": Normal(),
    "t": StudentsT(),
    "skewt": SkewStudent(),
}


def standardized_quantile(
    alpha: float,
    dist_name: str,
    dof: float = np.nan,
    skew: float = np.nan,
) -> float:
    """Return lower-tail quantile q_alpha of unit-variance standardized distribution."""
    if dist_name == "normal":
        return float(_DIST_MAP["normal"].ppf(alpha))
    if dist_name == "t":
        return float(_DIST_MAP["t"].ppf(alpha, parameters=[dof]))
    if dist_name == "skewt":
        return float(_DIST_MAP["skewt"].ppf(alpha, parameters=[dof, skew]))
    raise ValueError(f"Unsupported distribution: {dist_name}")


def standardized_expected_shortfall(
    alpha: float,
    dist_name: str,
    dof: float = np.nan,
    skew: float = np.nan,
    n_grid: int = 200,
) -> float:
    """Return E[z | z <= q_alpha] for unit-variance standardized distribution.

    Uses closed-form for Normal and midpoint quantile integration for Student-t
    and Hansen Skewed-t so it stays exact for asymmetric fat-tailed densities.
    """
    if dist_name == "normal":
        q = stats.norm.ppf(alpha)
        return float(-stats.norm.pdf(q) / alpha)

    # Midpoint grid strictly inside (0, alpha) to avoid endpoint infinities
    u_grid = (np.arange(n_grid) + 0.5) / n_grid * alpha
    if dist_name == "t":
        qs = _DIST_MAP["t"].ppf(u_grid, parameters=[dof])
    elif dist_name == "skewt":
        qs = _DIST_MAP["skewt"].ppf(u_grid, parameters=[dof, skew])
    else:
        raise ValueError(f"Unsupported distribution: {dist_name}")
    return float(np.mean(qs))


def compute_var_es_series(
    mean_fc: pd.Series,
    vol_fc: pd.Series,
    alpha: float,
    dist_name: str,
    dof_series: Optional[pd.Series] = None,
    skew_series: Optional[pd.Series] = None,
) -> Tuple[pd.Series, pd.Series]:
    """Compute time-varying daily VaR and ES series (negative return thresholds)."""
    idx = mean_fc.index
    mu = mean_fc.to_numpy(dtype=float)
    sigma = vol_fc.to_numpy(dtype=float)
    n = len(idx)

    if dist_name == "normal":
        q_arr = np.full(n, standardized_quantile(alpha, "normal"))
        es_std_arr = np.full(n, standardized_expected_shortfall(alpha, "normal"))
    else:
        dofs = dof_series.to_numpy(dtype=float)
        skews = skew_series.to_numpy(dtype=float) if skew_series is not None else np.full(n, np.nan)
        q_arr = np.empty(n, dtype=float)
        es_std_arr = np.empty(n, dtype=float)

        # Cache per unique (dof, skew) block (updates only every 21d refit)
        cache: dict[tuple[float, float], tuple[float, float]] = {}
        for i in range(n):
            key = (round(float(dofs[i]), 8), round(float(skews[i]), 8) if dist_name == "skewt" else 0.0)
            if key not in cache:
                cache[key] = (
                    standardized_quantile(alpha, dist_name, dof=dofs[i], skew=skews[i]),
                    standardized_expected_shortfall(alpha, dist_name, dof=dofs[i], skew=skews[i]),
                )
            q_arr[i], es_std_arr[i] = cache[key]

    var_series = pd.Series(mu + sigma * q_arr, index=idx, name=f"VaR_{int((1-alpha)*100)}")
    es_series = pd.Series(mu + sigma * es_std_arr, index=idx, name=f"ES_{int((1-alpha)*100)}")
    return var_series, es_series


def _safe_log_binom(k: int, n: int, p: float) -> float:
    """Compute k*ln(p) + (n-k)*ln(1-p) safely when k=0 or k=n."""
    total = 0.0
    if k > 0:
        total += k * np.log(max(p, 1e-15))
    if (n - k) > 0:
        total += (n - k) * np.log(max(1.0 - p, 1e-15))
    return float(total)


def kupiec_pof_test(hits: np.ndarray, alpha: float) -> Tuple[float, float]:
    """Kupiec (1995) Proportion of Failures (unconditional coverage) LR test.

    H0: True breach probability equals ``alpha``.
    Returns ``(LR_uc, p_value)`` with chi-square(df=1) reference distribution.
    """
    n_obs = len(hits)
    n_fail = int(np.sum(hits))
    p_hat = n_fail / n_obs

    log_l0 = _safe_log_binom(n_fail, n_obs, alpha)
    log_l1 = _safe_log_binom(n_fail, n_obs, p_hat)
    lr_uc = float(max(0.0, -2.0 * (log_l0 - log_l1)))
    pval = float(1.0 - stats.chi2.cdf(lr_uc, df=1))
    return lr_uc, pval


def christoffersen_independence_test(hits: np.ndarray) -> Tuple[float, float]:
    """Christoffersen (1998) Markov independence LR test on VaR breach sequence.

    H0: Breaches are serially independent (do not cluster together).
    Returns ``(LR_ind, p_value)`` with chi-square(df=1) reference distribution.
    """
    h = np.asarray(hits, dtype=int)
    h_prev, h_curr = h[:-1], h[1:]

    n00 = int(np.sum((h_prev == 0) & (h_curr == 0)))
    n01 = int(np.sum((h_prev == 0) & (h_curr == 1)))
    n10 = int(np.sum((h_prev == 1) & (h_curr == 0)))
    n11 = int(np.sum((h_prev == 1) & (h_curr == 1)))

    n_total = n00 + n01 + n10 + n11
    pi0 = n01 / (n00 + n01) if (n00 + n01) > 0 else 0.0
    pi1 = n11 / (n10 + n11) if (n10 + n11) > 0 else 0.0
    pi = (n01 + n11) / n_total if n_total > 0 else 0.0

    log_l0 = _safe_log_binom(n01 + n11, n_total, pi)
    log_l1 = _safe_log_binom(n01, n00 + n01, pi0) + _safe_log_binom(n11, n10 + n11, pi1)

    lr_ind = float(max(0.0, -2.0 * (log_l0 - log_l1)))
    pval = float(1.0 - stats.chi2.cdf(lr_ind, df=1))
    return lr_ind, pval


def basel_traffic_light(n_breaches: int, n_obs: int, alpha: float) -> str:
    """Standard Basel traffic-light zone for 99% VaR scaled per 250 trading days."""
    if abs(alpha - 0.01) > 1e-6:
        return "N/A"
    scaled_250 = n_breaches * (250.0 / n_obs)
    if scaled_250 < 5.0:
        return "Green"
    if scaled_250 < 10.0:
        return "Yellow"
    return "Red"


def backtest_var_es(
    model_name: str,
    actual_returns: pd.Series,
    var_series: pd.Series,
    es_series: pd.Series,
    alpha: float,
) -> dict:
    """Run full VaR & ES backtest suite for one model at tail probability alpha."""
    aligned = actual_returns.index.intersection(var_series.index)
    r = actual_returns.loc[aligned].to_numpy(dtype=float)
    v = var_series.loc[aligned].to_numpy(dtype=float)
    es = es_series.loc[aligned].to_numpy(dtype=float)

    hits = (r < v).astype(int)
    n_obs = len(hits)
    n_breach = int(hits.sum())
    expected = n_obs * alpha
    breach_rate = 100.0 * n_breach / n_obs

    lr_uc, p_uc = kupiec_pof_test(hits, alpha)
    lr_ind, p_ind = christoffersen_independence_test(hits)
    lr_cc = lr_uc + lr_ind
    p_cc = float(1.0 - stats.chi2.cdf(lr_cc, df=2))

    # Tail loss calibration: actual avg loss vs predicted avg ES on breach days
    actual_tail = float(r[hits == 1].mean()) if n_breach > 0 else np.nan
    pred_es_tail = float(es[hits == 1].mean()) if n_breach > 0 else np.nan

    return {
        "Model": model_name,
        "Expected": round(expected, 1),
        "Breaches": n_breach,
        "Rate (%)": round(breach_rate, 2),
        "Target (%)": round(100.0 * alpha, 2),
        "Kupiec LR": round(lr_uc, 3),
        "Kupiec p": round(p_uc, 4),
        "Indep. p": round(p_ind, 4),
        "Cond. Cov. p": round(p_cc, 4),
        "CC Verdict": "PASS" if p_cc >= 0.05 else "FAIL",
        "Avg ES (%)": round(float(es.mean()), 3),
        "Actual Breach Mean": round(actual_tail, 3) if pd.notna(actual_tail) else np.nan,
        "Pred ES on Breaches": round(pred_es_tail, 3) if pd.notna(pred_es_tail) else np.nan,
        "Basel Zone": basel_traffic_light(n_breach, n_obs, alpha),
    }
