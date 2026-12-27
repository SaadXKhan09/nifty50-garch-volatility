"""Publication-ready Exploratory Data Analysis plots for NIFTY 50 returns."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"

# Consistent portfolio-ready visual style
PALETTE = {
    "price": "#1f4e79",
    "returns": "#2c6fb2",
    "vol": "#c0392b",
    "normal": "#e67e22",
    "accent": "#16a085",
    "muted": "#7f8c8d",
}


def set_plot_style() -> None:
    """Apply clean matplotlib/seaborn defaults across all project figures."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#cccccc",
            "axes.titleweight": "bold",
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.7,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#dddddd",
        }
    )


def _save_fig(fig: plt.Figure, filename: str, output_dir: Optional[Path] = None) -> Path:
    save_dir = Path(output_dir) if output_dir else FIGURES_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / filename
    fig.savefig(path, dpi=200, bbox_inches="tight")
    return path


def compute_summary_stats(returns: pd.Series) -> pd.DataFrame:
    """Compute core descriptive & normality statistics for a return series."""
    r = returns.dropna()
    jb_stat, jb_pval = stats.jarque_bera(r)
    rows = {
        "Observations": f"{len(r):,}",
        "Mean (%)": f"{r.mean():.4f}",
        "Std Dev (%)": f"{r.std(ddof=1):.4f}",
        "Annualized Vol (%)": f"{r.std(ddof=1) * np.sqrt(252):.2f}",
        "Min (%)": f"{r.min():.2f}",
        "Median (%)": f"{r.median():.4f}",
        "Max (%)": f"{r.max():.2f}",
        "Skewness": f"{stats.skew(r, bias=False):.3f}",
        "Excess Kurtosis": f"{stats.kurtosis(r, fisher=True, bias=False):.3f}",
        "Jarque-Bera Stat": f"{jb_stat:,.2f}",
        "Jarque-Bera p-value": f"{jb_pval:.2e}",
    }
    return pd.DataFrame.from_dict(rows, orient="index", columns=["Value"])


def plot_price_and_returns(
    df: pd.DataFrame,
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """3-panel chart: Close price, daily log returns, and 21-day annualized vol."""
    set_plot_style()
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True)

    # Panel 1: Price level
    axes[0].plot(df.index, df["Close"], color=PALETTE["price"], linewidth=1.25)
    axes[0].set_title("NIFTY 50 Closing Price (2010–Present)")
    axes[0].set_ylabel("Index Level")

    # Annotate key historical market stress events if present in range
    events = [
        ("2015-08-24", "2015 Selloff", (0, -34)),
        ("2020-03-23", "COVID-19 Crash", (14, -26)),
        ("2024-06-04", "2024 Election Drop", (-110, 26)),
    ]
    for date_str, label, offset in events:
        dt = pd.Timestamp(date_str)
        if dt in df.index:
            val = df.loc[dt, "Close"]
            axes[0].scatter([dt], [val], color=PALETTE["vol"], s=26, zorder=5)
            axes[0].annotate(
                label,
                xy=(dt, val),
                xytext=offset,
                textcoords="offset points",
                fontsize=8.5,
                color=PALETTE["vol"],
                fontweight="bold",
                arrowprops={"arrowstyle": "->", "color": PALETTE["vol"], "lw": 0.9},
            )

    # Panel 2: Daily percentage log returns (volatility clustering)
    axes[1].plot(
        df.index, df["log_ret_pct"], color=PALETTE["returns"], linewidth=0.55, alpha=0.85
    )
    axes[1].axhline(0, color="#333333", linewidth=0.7, alpha=0.7)
    axes[1].set_title("Daily Percentage Log Returns — Volatility Clustering")
    axes[1].set_ylabel("Log Return (%)")

    # Panel 3: 21-day (~1 month) rolling annualized volatility
    rolling_vol = df["log_ret_pct"].rolling(window=21).std() * np.sqrt(252)
    uncond_vol = df["log_ret_pct"].std() * np.sqrt(252)
    axes[2].plot(
        df.index, rolling_vol, color=PALETTE["vol"], linewidth=1.05, label="21-day Rolling Ann. Vol"
    )
    axes[2].fill_between(df.index, 0, rolling_vol, color=PALETTE["vol"], alpha=0.14)
    axes[2].axhline(
        uncond_vol,
        color="#222222",
        linestyle="--",
        linewidth=1.0,
        label=f"Full-Sample Ann. Vol ({uncond_vol:.1f}%)",
    )
    axes[2].set_title("Rolling 21-Day Annualized Volatility (%)")
    axes[2].set_ylabel("Ann. Volatility (%)")
    axes[2].set_xlabel("Date")
    axes[2].legend(loc="upper right")
    axes[2].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout(h_pad=1.6)
    if save:
        _save_fig(fig, "01_price_and_returns.png", output_dir)
    return fig


def plot_distribution_and_qq(
    returns: pd.Series,
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """2-panel chart: Return distribution vs Normal PDF and Normal Q-Q plot."""
    set_plot_style()
    r = returns.dropna()
    mu, sigma = r.mean(), r.std(ddof=1)
    skew_val = stats.skew(r, bias=False)
    ex_kurt = stats.kurtosis(r, fisher=True, bias=False)
    jb_stat, jb_pval = stats.jarque_bera(r)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    # Panel 1: Histogram + KDE vs Normal
    sns.histplot(
        r,
        bins=90,
        stat="density",
        color=PALETTE["returns"],
        alpha=0.45,
        edgecolor="none",
        ax=axes[0],
        label="NIFTY 50 Returns",
    )
    sns.kdeplot(r, color=PALETTE["price"], linewidth=1.8, ax=axes[0], label="Empirical KDE")
    x = np.linspace(r.min(), r.max(), 500)
    axes[0].plot(
        x,
        stats.norm.pdf(x, mu, sigma),
        color=PALETTE["normal"],
        linestyle="--",
        linewidth=1.9,
        label="Fitted Normal Curve",
    )
    axes[0].set_xlim(-6.5, 6.5)
    axes[0].set_title("Return Distribution vs. Normal Curve")
    axes[0].set_xlabel("Daily Log Return (%)")
    axes[0].set_ylabel("Density")
    axes[0].legend(loc="upper right", fontsize=9)

    stat_box = (
        f"Mean: {mu:.4f}%\n"
        f"Std Dev: {sigma:.4f}%\n"
        f"Skewness: {skew_val:.3f}\n"
        f"Excess Kurtosis: {ex_kurt:.2f}\n"
        f"JB Stat: {jb_stat:,.0f} (p={jb_pval:.1e})"
    )
    axes[0].text(
        0.03,
        0.95,
        stat_box,
        transform=axes[0].transAxes,
        va="top",
        fontsize=8.8,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.92},
    )

    # Panel 2: Normal Q-Q Plot
    (osm, osr), (slope, intercept, _) = stats.probplot(r, dist="norm")
    axes[1].scatter(osm, osr, s=11, alpha=0.55, color=PALETTE["returns"], edgecolors="none")
    line_x = np.array([osm.min(), osm.max()])
    axes[1].plot(line_x, slope * line_x + intercept, color=PALETTE["vol"], linewidth=1.6, linestyle="--")
    axes[1].set_title("Normal Q-Q Plot (Heavy Tails & Downside Skew)")
    axes[1].set_xlabel("Theoretical Normal Quantiles")
    axes[1].set_ylabel("Observed Return Quantiles (%)")

    fig.tight_layout(w_pad=2.0)
    if save:
        _save_fig(fig, "02_distribution_and_qq.png", output_dir)
    return fig


def plot_acf_pacf_stylized_facts(
    returns: pd.Series,
    lags: int = 30,
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """2x2 ACF/PACF grid comparing r_t, r_t^2, and |r_t|."""
    set_plot_style()
    r = returns.dropna()
    r_sq = r ** 2
    r_abs = r.abs()

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))

    plot_acf(r, lags=lags, zero=False, ax=axes[0, 0], color=PALETTE["price"], alpha=0.05)
    axes[0, 0].set_title("ACF of Daily Log Returns ($r_t$)")
    axes[0, 0].set_ylim(-0.15, 0.15)

    plot_acf(r_sq, lags=lags, zero=False, ax=axes[0, 1], color=PALETTE["vol"], alpha=0.05)
    axes[0, 1].set_title("ACF of Squared Returns ($r_t^2$) — Volatility Clustering")
    axes[0, 1].set_ylim(-0.10, 0.45)

    plot_acf(r_abs, lags=lags, zero=False, ax=axes[1, 0], color=PALETTE["accent"], alpha=0.05)
    axes[1, 0].set_title("ACF of Absolute Returns ($|r_t|$) — Long Persistence")
    axes[1, 0].set_ylim(-0.10, 0.35)

    plot_pacf(
        r_sq,
        lags=lags,
        zero=False,
        method="ywm",
        ax=axes[1, 1],
        color=PALETTE["normal"],
        alpha=0.05,
    )
    axes[1, 1].set_title("PACF of Squared Returns ($r_t^2$)")
    axes[1, 1].set_ylim(-0.18, 0.38)

    for ax in axes.ravel():
        ax.set_xlabel("Lag (Trading Days)")
        ax.set_ylabel("Correlation")

    fig.tight_layout(h_pad=2.0, w_pad=1.8)
    if save:
        _save_fig(fig, "03_acf_pacf_stylized_facts.png", output_dir)
    return fig


def plot_leverage_and_annual_vol(
    returns: pd.Series,
    save: bool = True,
    output_dir: Optional[Path] = None,
) -> plt.Figure:
    """2-panel chart: Leverage-effect preview & annual volatility regimes."""
    set_plot_style()
    r = returns.dropna()

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    # Panel 1: Asymmetric response preview using ROBUST MEDIAN next-day squared return
    # (Raw mean is heavily distorted by 2020-03-20 +5.67% -> 2020-03-23 -13.90%!)
    pair = pd.DataFrame({"ret_t": r, "next_sq_ret": (r.shift(-1)) ** 2}).dropna()
    edges = [-np.inf, -3, -2, -1, 0, 1, 2, 3, np.inf]
    labels = ["<-3%", "-3 to -2%", "-2 to -1%", "-1 to 0%", "0 to 1%", "1 to 2%", "2 to 3%", ">3%"]
    pair["bin"] = pd.cut(pair["ret_t"], bins=edges, labels=labels)
    grouped = pair.groupby("bin", observed=True)["next_sq_ret"].median()

    bar_colors = [PALETTE["vol"] if i < 4 else PALETTE["accent"] for i in range(len(grouped))]
    axes[0].bar(range(len(grouped)), grouped.values, color=bar_colors, alpha=0.88, width=0.68)
    axes[0].set_xticks(range(len(grouped)))
    axes[0].set_xticklabels(grouped.index, rotation=32, ha="right", fontsize=8.8)
    axes[0].set_title("Asymmetry Preview: Median Next-Day Variance by $r_t$")
    axes[0].set_xlabel("Today's Return Bucket ($r_t$)")
    axes[0].set_ylabel("Median Next-Day $r_{t+1}^2$ (%$^2$)")

    # Panel 2: Annualized volatility by calendar year
    annual_vol = r.groupby(r.index.year).std(ddof=1) * np.sqrt(252)
    avg_ann = r.std(ddof=1) * np.sqrt(252)
    yr_colors = [PALETTE["vol"] if v > avg_ann * 1.2 else PALETTE["price"] for v in annual_vol.values]
    axes[1].bar(annual_vol.index.astype(str), annual_vol.values, color=yr_colors, alpha=0.88, width=0.68)
    axes[1].axhline(
        avg_ann,
        color="#222222",
        linestyle="--",
        linewidth=1.1,
        label=f"Overall Avg ({avg_ann:.1f}%)",
    )
    axes[1].set_title("NIFTY 50 Annualized Volatility by Year")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Annualized Volatility (%)")
    axes[1].tick_params(axis="x", rotation=40)
    axes[1].legend(loc="upper right")

    fig.tight_layout(w_pad=2.0)
    if save:
        _save_fig(fig, "04_leverage_and_annual_vol.png", output_dir)
    return fig
