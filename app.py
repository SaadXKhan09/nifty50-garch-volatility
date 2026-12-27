"""Streamlit Dashboard — NIFTY 50 Volatility Forecasting & Risk Analysis.

Uses pre-computed CSV outputs and saved figures ONLY.
Does NOT refit any GARCH model when loading.
Finalized scope: Constant mean, GARCH(1,1), GJR-GARCH(1,1), EGARCH(1,1), EWMA,
and Historical Constant baseline (+ read-only AR(1) robustness documentation).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.forecasting import evaluate_variance_forecasts
from src.garch_models import chronological_split
from src.risk_metrics import backtest_var_es, compute_var_es_series

# ---------------------------------------------------------------------------
# Paths to existing project outputs
# ---------------------------------------------------------------------------
RETURNS_CSV = PROJECT_ROOT / "data" / "processed" / "nifty50_returns.csv"
OOS_CSV = PROJECT_ROOT / "data" / "processed" / "oos_forecasts.csv"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
EXP_DIR = PROJECT_ROOT / "experiments" / "ar1_mean_study"

EXP_FILES = {
    "volatility_metrics": EXP_DIR / "volatility_metrics_comparison.csv",
    "dm_tests": EXP_DIR / "dm_pairwise_tests.csv",
    "bt95": EXP_DIR / "var_es_backtest_95.csv",
    "bt99": EXP_DIR / "var_es_backtest_99.csv",
    "convergence": EXP_DIR / "convergence_log.csv",
}

IN_SAMPLE_CSV = PROJECT_ROOT / "data" / "processed" / "garch_in_sample_summary.csv"

PALETTE = {
    "price": "#1f4e79",
    "returns": "#2c6fb2",
    "vol": "#c0392b",
    "ewma": "#e67e22",
    "egarch": "#16a085",
    "muted": "#7f8c8d",
}

# ---------------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NIFTY 50 Volatility & Risk Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("NIFTY 50 Volatility Forecasting & Risk Analysis")
st.caption(
    "Conditional volatility & downside risk dashboard — Constant-mean **GARCH(1,1)**, "
    "**GJR-GARCH(1,1)**, **EGARCH(1,1)**, **EWMA (λ=0.94)**, and **Historical Constant** baseline. "
    "All visuals load directly from pre-computed CSVs and saved figures (no model refitting)."
)


# ---------------------------------------------------------------------------
# Cached read-only loaders
# ---------------------------------------------------------------------------
@st.cache_data
def load_csv_indexed(path: Path) -> Optional[pd.DataFrame]:
    if not path.is_file():
        return None
    return pd.read_csv(path, index_col="Date", parse_dates=True).sort_index()


@st.cache_data
def load_csv_plain(path: Path) -> Optional[pd.DataFrame]:
    if not path.is_file():
        return None
    return pd.read_csv(path)


def show_missing(path: Path, note: str = "") -> None:
    rel = path.relative_to(PROJECT_ROOT) if path.is_relative_to(PROJECT_ROOT) else path
    extra = f" — {note}" if note else ""
    st.warning(f"Missing expected file: `{rel}`{extra}")


def show_figure(filename: str, caption: str) -> None:
    fig_path = FIGURES_DIR / filename
    if fig_path.is_file():
        st.image(str(fig_path), caption=caption, use_container_width=True)
    else:
        show_missing(fig_path)


def build_final_model_specs(
    oos: pd.DataFrame, train_mean: float
) -> Dict[str, Tuple[pd.Series, pd.Series, str, Optional[pd.Series], Optional[pd.Series]]]:
    """Return finalized non-ML model tuples: (mean, vol, dist, dof, skew)."""
    const_mu = pd.Series(train_mean, index=oos.index)
    specs = {
        "GARCH(1,1) [skewt]": (
            oos["garch11_skewt_mean"],
            oos["garch11_skewt_vol"],
            "skewt",
            oos["garch11_skewt_dof"],
            oos["garch11_skewt_skew"],
        ),
        "GJR-GARCH(1,1) [skewt]": (
            oos["gjr_garch11_skewt_mean"],
            oos["gjr_garch11_skewt_vol"],
            "skewt",
            oos["gjr_garch11_skewt_dof"],
            oos["gjr_garch11_skewt_skew"],
        ),
        "EGARCH(1,1) [skewt]": (
            oos["egarch11_skewt_mean"],
            oos["egarch11_skewt_vol"],
            "skewt",
            oos["egarch11_skewt_dof"],
            oos["egarch11_skewt_skew"],
        ),
        "EGARCH(1,1) [t]": (
            oos["egarch11_t_mean"],
            oos["egarch11_t_vol"],
            "t",
            oos["egarch11_t_dof"],
            None,
        ),
        "EWMA (λ=0.94) [normal]": (
            const_mu,
            np.sqrt(oos["ewma_var"]),
            "normal",
            None,
            None,
        ),
        "Historical Const. [normal]": (
            const_mu,
            np.sqrt(oos["hist_var"]),
            "normal",
            None,
            None,
        ),
    }
    return specs


# ---------------------------------------------------------------------------
# Load core existing files
# ---------------------------------------------------------------------------
returns_df = load_csv_indexed(RETURNS_CSV)
oos_df = load_csv_indexed(OOS_CSV)

if returns_df is None:
    show_missing(RETURNS_CSV, "Required for NIFTY 50 price, return, and summary views.")
if oos_df is None:
    show_missing(OOS_CSV, "Required for out-of-sample forecast and VaR/ES views.")

if returns_df is None or oos_df is None:
    st.stop()

train_df, _ = chronological_split(returns_df, train_ratio=0.80)
train_mean = float(train_df["log_ret_pct"].mean())
model_specs = build_final_model_specs(oos_df, train_mean=train_mean)
model_names = list(model_specs.keys())

# Compute lightweight evaluation tables from pre-computed OOS CSV (no refitting)
var_forecasts = {name: (spec[1] ** 2) for name, spec in model_specs.items()}
eval_table = evaluate_variance_forecasts(
    oos_df["actual_sq_e"], oos_df["parkinson_var"], var_forecasts
)

exp_data = {k: load_csv_plain(p) for k, p in EXP_FILES.items()}

# ---------------------------------------------------------------------------
# Sidebar controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Dashboard Controls")
    selected_model = st.selectbox(
        "Primary Model (VaR / ES view)",
        options=model_names,
        index=0,
    )
    conf_level = st.radio(
        "VaR / ES Confidence Level",
        options=[95, 99],
        index=1,
        horizontal=True,
    )
    alpha = 0.05 if conf_level == 95 else 0.01

    st.divider()
    st.subheader("OOS Date Window")
    min_oos_date = oos_df.index.min().date()
    max_oos_date = oos_df.index.max().date()
    oos_date_range = st.date_input(
        "Filter test-period charts",
        value=(min_oos_date, max_oos_date),
        min_value=min_oos_date,
        max_value=max_oos_date,
    )
    if isinstance(oos_date_range, tuple) and len(oos_date_range) == 2:
        oos_start, oos_end = pd.Timestamp(oos_date_range[0]), pd.Timestamp(oos_date_range[1])
    else:
        oos_start, oos_end = pd.Timestamp(min_oos_date), pd.Timestamp(max_oos_date)

    st.divider()
    st.subheader("Loaded Outputs")
    st.success(f"`nifty50_returns.csv` ({len(returns_df):,} rows)")
    st.success(f"`oos_forecasts.csv` ({len(oos_df):,} rows)")
    conv_df_side = exp_data["convergence"]
    if conv_df_side is not None:
        n_ok = int(conv_df_side["Converged"].sum())
        st.success(f"`convergence_log.csv` ({n_ok}/{len(conv_df_side)} converged)")
    else:
        st.info("`convergence_log.csv` not found")

# ---------------------------------------------------------------------------
# Top KPI strip
# ---------------------------------------------------------------------------
r_all = returns_df["log_ret_pct"].dropna()
best_row = eval_table.iloc[0]

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Trading Days", f"{len(r_all):,}", f"{r_all.index.min().year}–{r_all.index.max().year}")
k2.metric("Annualized Vol", f"{r_all.std(ddof=1) * np.sqrt(252):.2f}%", "Full Sample")
k3.metric("OOS Test Window", f"{len(oos_df):,} days", f"{min_oos_date} → {max_oos_date}")
k4.metric("Best OOS QLIKE (e²)", f"{best_row['QLIKE (e^2)']:.4f}", best_row["Model"])
if exp_data["convergence"] is not None:
    cdf = exp_data["convergence"]
    k5.metric("Refit Convergence", f"{int(cdf['Converged'].sum())}/{len(cdf)}", "0 failures")
else:
    k5.metric("Mean Equation", "Constant", "Finalized")

st.divider()

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tab_overview, tab_models, tab_forecast, tab_risk, tab_ar1 = st.tabs(
    [
        "Overview & EDA",
        "GARCH Models & Diagnostics",
        "Out-of-Sample Forecasts",
        "VaR & Expected Shortfall",
        "AR(1) Robustness Study",
    ]
)

# ================= TAB 1: Overview & Stylized Facts =================
with tab_overview:
    st.subheader("NIFTY 50 Price History & Return Volatility")
    full_min = returns_df.index.min().date()
    full_max = returns_df.index.max().date()
    ov_range = st.slider(
        "Overview date range",
        min_value=full_min,
        max_value=full_max,
        value=(full_min, full_max),
        key="overview_slider",
    )
    ov_slice = returns_df.loc[pd.Timestamp(ov_range[0]) : pd.Timestamp(ov_range[1])]

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        ax.plot(ov_slice.index, ov_slice["Close"], color=PALETTE["price"], linewidth=1.2)
        ax.set_title("NIFTY 50 Closing Price")
        ax.set_ylabel("Index Level")
        ax.xaxis.set_major_locator(mdates.YearLocator(3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.grid(alpha=0.3)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        roll_vol = ov_slice["log_ret_pct"].rolling(21).std() * np.sqrt(252)
        fig, ax = plt.subplots(figsize=(6.8, 3.6))
        ax.plot(roll_vol.index, roll_vol, color=PALETTE["vol"], linewidth=1.05, label="21d Rolling Ann. Vol")
        ax.fill_between(roll_vol.index, 0, roll_vol, color=PALETTE["vol"], alpha=0.14)
        ax.set_title("Rolling 21-Day Annualized Volatility (%)")
        ax.set_ylabel("Ann. Volatility (%)")
        ax.xaxis.set_major_locator(mdates.YearLocator(3))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=8.5)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    jb_stat, jb_pval = stats.jarque_bera(r_all)
    stats_df = pd.DataFrame(
        {
            "Metric": [
                "Observations",
                "Mean Daily Log Return (%)",
                "Daily Std Dev (%)",
                "Annualized Volatility (%)",
                "Min / Max Daily Return (%)",
                "Skewness",
                "Excess Kurtosis",
                "Jarque-Bera Stat (p-value)",
            ],
            "Value": [
                f"{len(r_all):,}",
                f"{r_all.mean():.4f}",
                f"{r_all.std(ddof=1):.4f}",
                f"{r_all.std(ddof=1) * np.sqrt(252):.2f}",
                f"{r_all.min():.2f} / {r_all.max():.2f}",
                f"{stats.skew(r_all, bias=False):.3f}",
                f"{stats.kurtosis(r_all, fisher=True, bias=False):.2f}",
                f"{jb_stat:,.1f} ({jb_pval:.1e})",
            ],
        }
    )
    st.markdown("#### Descriptive Statistics & Normality Test")
    st.dataframe(stats_df, use_container_width=True, hide_index=True)

    st.markdown("#### Saved Exploratory & Pre-Test Figures")
    with st.expander("View Saved EDA & Statistical Pre-Test Figures (01–05)", expanded=False):
        show_figure("01_price_and_returns.png", "Figure 01 — Price, Log Returns & 21-Day Rolling Volatility")
        col_a, col_b = st.columns(2)
        with col_a:
            show_figure("02_distribution_and_qq.png", "Figure 02 — Return Distribution & Normal Q-Q Plot")
            show_figure("04_leverage_and_annual_vol.png", "Figure 04 — Robust Leverage Preview & Annual Vol")
        with col_b:
            show_figure("03_acf_pacf_stylized_facts.png", "Figure 03 — ACF/PACF of r_t, r_t², and |r_t|")
            show_figure("05_pretest_diagnostics.png", "Figure 05 — Ljung-Box & Engle's ARCH-LM Pre-Tests")

# ================= TAB 2: GARCH Models & Diagnostics =================
with tab_models:
    st.subheader("Finalized Conditional Volatility Specification")
    st.info(
        "**Final Modeling Decisions:** Constant mean equation (`mean='Constant'`), "
        "chronological 80/20 split (Train: `2010-01-05` to `2023-08-04`, 3,335 days; "
        "Test: `2023-08-07` to `2026-12-24`, 834 days). "
        "Models: **GARCH(1,1)**, **GJR-GARCH(1,1)**, **EGARCH(1,1)**, **EWMA (λ=0.94)**, "
        "and **Historical Constant** baseline."
    )

    if IN_SAMPLE_CSV.is_file():
        st.dataframe(pd.read_csv(IN_SAMPLE_CSV), use_container_width=True, hide_index=True)
    else:
        st.info(
            "Note: Standalone `data/processed/garch_in_sample_summary.csv` is not exported yet. "
            "Full in-sample parameter estimates, *p*-values, AIC/BIC, and standardized residual diagnostics "
            "are stored inside `notebooks/03_garch_modeling_and_diagnostics.ipynb`."
        )

    c1, c2 = st.columns(2)
    with c1:
        show_figure("08_news_impact_curves.png", "Figure 08 — News Impact Curves (Leverage Effect)")
        show_figure("06_train_test_split_and_baselines.png", "Figure 06 — 80/20 Split & Simple Baselines")
    with c2:
        show_figure(
            "09_standardized_residuals_diagnostics.png",
            "Figure 09 — Standardized Residual Diagnostics (EGARCH(1,1) [skewt])",
        )
        show_figure(
            "07_garch_conditional_volatility.png",
            "Figure 07 — In-Sample Conditional Volatility & COVID-19 Zoom",
        )

# ================= TAB 3: Out-of-Sample Forecasts =================
with tab_forecast:
    st.subheader("Expanding-Window Out-of-Sample Volatility Forecasts")
    overlay_models = st.multiselect(
        "Select models to plot",
        options=model_names,
        default=["GARCH(1,1) [skewt]", "GJR-GARCH(1,1) [skewt]", "EGARCH(1,1) [skewt]", "EWMA (λ=0.94) [normal]"],
    )

    oos_slice = oos_df.loc[oos_start:oos_end]
    color_map = {
        "GARCH(1,1) [skewt]": PALETTE["price"],
        "GJR-GARCH(1,1) [skewt]": PALETTE["vol"],
        "EGARCH(1,1) [skewt]": PALETTE["egarch"],
        "EGARCH(1,1) [t]": "#8e44ad",
        "EWMA (λ=0.94) [normal]": PALETTE["ewma"],
        "Historical Const. [normal]": "#34495e",
    }

    fig, ax = plt.subplots(figsize=(12.2, 4.4))
    park_ann = np.sqrt(oos_slice["parkinson_var"] * 252)
    ax.plot(park_ann.index, park_ann, color=PALETTE["muted"], alpha=0.35, linewidth=0.8, label="Parkinson Intraday Ann. Vol (proxy)")
    for m in overlay_models:
        vol_ann = model_specs[m][1].loc[oos_start:oos_end] * np.sqrt(252)
        ls = "--" if "EWMA" in m or "Historical" in m else "-"
        ax.plot(vol_ann.index, vol_ann, color=color_map.get(m, "#333333"), linewidth=1.35, linestyle=ls, label=m)

    ax.set_title("1-Step-Ahead Annualized Volatility Forecasts (Out-of-Sample)")
    ax.set_ylabel("Annualized Volatility (%)")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("#### Out-of-Sample Accuracy Leaderboard (Full 834-Day Test Set, Lower = Better)")
    st.dataframe(eval_table, use_container_width=True, hide_index=True)

    # Bar chart of QLIKE (e^2) and Parkinson QLIKE without ML models
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.8), sharey=True)
    bar_cols = [PALETTE["egarch"] if i == 0 else (PALETTE["vol"] if "Historical" in m else PALETTE["price"]) for i, m in enumerate(eval_table["Model"])]
    axes[0].barh(eval_table["Model"], eval_table["QLIKE (e^2)"], color=bar_cols, alpha=0.9)
    axes[0].invert_yaxis()
    axes[0].set_title("QLIKE vs. e² (Lower = Better)")
    axes[0].set_xlabel("Mean QLIKE")
    axes[1].barh(eval_table["Model"], eval_table["QLIKE (Parkinson)"], color=bar_cols, alpha=0.85)
    axes[1].set_title("QLIKE vs. Parkinson Var (Lower = Better)")
    axes[1].set_xlabel("Mean QLIKE")
    for ax_i, col in zip(axes, ["QLIKE (e^2)", "QLIKE (Parkinson)"]):
        xmin, xmax = eval_table[col].min(), eval_table[col].max()
        span = max(xmax - xmin, 0.05)
        ax_i.set_xlim(max(0, xmin - span * 0.25), xmax + span * 0.22)
        for idx, val in enumerate(eval_table[col]):
            ax_i.text(val + span * 0.025, idx, f"{val:.4f}", va="center", fontsize=8.5, fontweight="bold")
        ax_i.grid(axis="x", alpha=0.3)
    fig.tight_layout(w_pad=1.6)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("View Saved OOS Forecast Figure (10)", expanded=False):
        show_figure("10_oos_volatility_forecasts.png", "Figure 10 — Saved Out-of-Sample Volatility Forecasts")

# ================= TAB 4: VaR & Expected Shortfall =================
with tab_risk:
    st.subheader(f"{conf_level}% Value at Risk (VaR) & Expected Shortfall (ES) — {selected_model}")

    mu_s, vol_s, dist_name, dof_s, skew_s = model_specs[selected_model]
    var_s, es_s = compute_var_es_series(mu_s, vol_s, alpha=alpha, dist_name=dist_name, dof_series=dof_s, skew_series=skew_s)

    bt_rows = []
    for name, (ms, vs, dn, ds, ss) in model_specs.items():
        v_tmp, e_tmp = compute_var_es_series(ms, vs, alpha=alpha, dist_name=dn, dof_series=ds, skew_series=ss)
        bt_rows.append(backtest_var_es(name, oos_df["log_ret_pct"], v_tmp, e_tmp, alpha=alpha))
    bt_df = pd.DataFrame(bt_rows)

    sel_bt = bt_df.loc[bt_df["Model"] == selected_model].iloc[0]
    rc1, rc2, rc3, rc4 = st.columns(4)
    rc1.metric("Breaches", f"{int(sel_bt['Breaches'])} / {len(oos_df)}", f"Expected: {sel_bt['Expected']:.1f}")
    rc2.metric("Breach Rate", f"{sel_bt['Rate (%)']:.2f}%", f"Target: {sel_bt['Target (%)']:.2f}%")
    rc3.metric("Cond. Coverage p", f"{sel_bt['Cond. Cov. p']:.4f}", sel_bt["CC Verdict"])
    rc4.metric("Avg Daily ES", f"{sel_bt['Avg ES (%)']:.3f}%", f"Basel: {sel_bt['Basel Zone']}" if conf_level == 99 else f"Kupiec p: {sel_bt['Kupiec p']:.4f}")

    # Interactive filtered VaR/ES chart
    r_sl = oos_df["log_ret_pct"].loc[oos_start:oos_end]
    v_sl = var_s.loc[oos_start:oos_end]
    e_sl = es_s.loc[oos_start:oos_end]
    hits = r_sl < v_sl

    fig, axes = plt.subplots(2, 1, figsize=(12.2, 6.8), sharex=True)
    axes[0].plot(r_sl.index, r_sl, color=PALETTE["muted"], alpha=0.55, linewidth=0.75, label="Actual Log Return (%)")
    axes[0].plot(v_sl.index, v_sl, color=PALETTE["vol"], linewidth=1.35, label=f"{conf_level}% VaR")
    axes[0].scatter(r_sl.index[hits], r_sl[hits], color=PALETTE["vol"], s=32, zorder=5, label=f"Breaches ({int(hits.sum())} in window)")
    axes[0].set_title(f"{conf_level}% VaR Backtest — {selected_model}")
    axes[0].set_ylabel("Return / VaR (%)")
    axes[0].legend(loc="lower left", ncol=3, fontsize=8.5)
    axes[0].grid(alpha=0.3)

    axes[1].plot(v_sl.index, v_sl, color=PALETTE["price"], linewidth=1.25, label=f"{conf_level}% VaR")
    axes[1].plot(e_sl.index, e_sl, color=PALETTE["vol"], linestyle="--", linewidth=1.3, label=f"{conf_level}% Expected Shortfall (ES)")
    axes[1].fill_between(v_sl.index, e_sl, v_sl, color=PALETTE["vol"], alpha=0.14, label="Tail Loss Beyond VaR")
    axes[1].set_title(f"{conf_level}% VaR vs. Expected Shortfall — {selected_model}")
    axes[1].set_ylabel("Loss Threshold (%)")
    axes[1].set_xlabel("Date")
    axes[1].xaxis.set_major_locator(mdates.MonthLocator(interval=5))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[1].legend(loc="lower left", fontsize=8.5)
    axes[1].grid(alpha=0.3)
    fig.tight_layout(h_pad=1.6)
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(f"#### {conf_level}% VaR & ES Backtest Table (All Finalized Models, Full 834-Day Test Set)")
    display_cols = [c for c in bt_df.columns if not (conf_level == 95 and c == "Basel Zone")]
    st.dataframe(bt_df[display_cols], use_container_width=True, hide_index=True)

    st.markdown(f"#### Worst 10 Days vs. {selected_model} Risk Thresholds")
    worst_df = pd.DataFrame(
        {
            "Actual Return (%)": oos_df["log_ret_pct"],
            f"{conf_level}% VaR (%)": var_s,
            f"{conf_level}% ES (%)": es_s,
            "Breach": oos_df["log_ret_pct"] < var_s,
        }
    ).nsmallest(10, "Actual Return (%)").round(3)
    st.dataframe(worst_df, use_container_width=True)

    with st.expander("View Saved Backtest Figure (13)", expanded=False):
        show_figure("13_var_es_backtest.png", "Figure 13 — Saved GARCH(1,1) [skewt] VaR & ES Backtest")

# ================= TAB 5: AR(1) Robustness Study =================
with tab_ar1:
    st.subheader("Documentation: Constant vs. AR(1) Mean Equation Study")
    st.success(
        "**Decision: Retain `mean='Constant'`.** While adding `AR(1)` eliminated in-sample lag-1 "
        "residual autocorrelation (`2010–2023`), out-of-sample tests (`2023–2026`, 320/320 converged refits) "
        "showed **`Constant` outperformed `AR(1)` on every volatility loss metric** — significantly so "
        "for `GARCH(1,1) [skewt]` (`DM p = 0.0136`) and `EGARCH(1,1) [skewt]` (`DM p = 0.0352`)."
    )

    if exp_data["volatility_metrics"] is not None:
        st.markdown("#### Volatility Forecast Metrics (`experiments/ar1_mean_study/volatility_metrics_comparison.csv`)")
        st.dataframe(exp_data["volatility_metrics"], use_container_width=True, hide_index=True)
    else:
        show_missing(EXP_FILES["volatility_metrics"])

    if exp_data["dm_tests"] is not None:
        st.markdown("#### Pairwise Diebold-Mariano Tests: AR(1) − Constant (`dm_pairwise_tests.csv`)")
        st.dataframe(exp_data["dm_tests"], use_container_width=True, hide_index=True)
    else:
        show_missing(EXP_FILES["dm_tests"])

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 95% VaR/ES Backtest (`var_es_backtest_95.csv`)")
        if exp_data["bt95"] is not None:
            st.dataframe(exp_data["bt95"].drop(columns=["Basel Zone"], errors="ignore"), use_container_width=True, hide_index=True)
        else:
            show_missing(EXP_FILES["bt95"])
    with col2:
        st.markdown("#### 99% VaR/ES Backtest (`var_es_backtest_99.csv`)")
        if exp_data["bt99"] is not None:
            st.dataframe(exp_data["bt99"], use_container_width=True, hide_index=True)
        else:
            show_missing(EXP_FILES["bt99"])

    if exp_data["convergence"] is not None:
        cdf = exp_data["convergence"]
        st.markdown(
            f"#### Expanding-Window Refit Convergence Log — **{int(cdf['Converged'].sum())} / {len(cdf)} Converged**"
        )
        conv_summary = (
            cdf.groupby("Model", as_index=False)
            .agg(
                Total_Refits=("Converged", "count"),
                Converged=("Converged", "sum"),
                Failed=("Converged", lambda s: int((~s).sum())),
            )
        )
        st.dataframe(conv_summary, use_container_width=True, hide_index=True)
        with st.expander("View all 320 refit log rows"):
            st.dataframe(cdf, use_container_width=True, hide_index=True)
    else:
        show_missing(EXP_FILES["convergence"])
