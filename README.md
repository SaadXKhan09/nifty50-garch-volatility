
#Live Dashboard
https://nifty50-garch-volatility-9lefkzztaoxxyq9ylhvmvi.streamlit.app/


# Financial Market Volatility Forecasting and Risk Analysis using GARCH Models

A beginner-friendly, statistically rigorous time-series and machine learning portfolio project modeling daily volatility and downside risk of the **NIFTY 50 index (`^NSEI`, 2010–2026)**.

---

## Project Summary

This project tests key stylized facts of Indian equity index returns, compares symmetric and asymmetric conditional volatility models (**GARCH(1,1)**, **GJR-GARCH(1,1)**, **EGARCH(1,1)**) across **Normal**, **Student-*t***, and **Skewed-*t*** innovation distributions, benchmarks them out-of-sample against **Historical Constant Volatility**, **EWMA ($\lambda = 0.94$)**, and **ML models (Ridge & Random Forest)**, and validates daily **95% & 99% Value at Risk (VaR)** and **Expected Shortfall (ES)** via formal **Kupiec POF** and **Christoffersen** backtests.

---

## Key Empirical Findings

### 1. Stylized Facts & Pre-Tests (4,169 trading days: `2010-01-05` to `2026-12-24`)
- **Non-normality:** Mean daily log return `+0.0378%`, std dev `1.0382%` (**`16.48%` annualized**), skewness **`-0.866`**, excess kurtosis **`13.22`**, Jarque-Bera = **`30,779.61` ($p \approx 0$)**.
- **Stationarity (ADF + KPSS):** Raw closing prices are non-stationary ($I(1)$); percentage log returns are strictly stationary ($I(0)$, ADF = `-18.04`, $p = 2.66 \times 10^{-30}$; KPSS = `0.0394`, $p \ge 0.10$).
- **ARCH Effects:** Engle's ARCH-LM(10) = **`996.10` ($p = 1.3 \times 10^{-207}$)**; Ljung-Box on $e_t^2$ (lag 10) = **`2,334.72` ($p \approx 0$)**.
- **Mean Equation:** **Constant Mean `(0,0,0)`** beats AR(1), MA(1), ARMA(1,1), and AR(2) on both **AIC (`12,146.77`)** and **BIC (`12,159.44`)**.

### 2. In-Sample GARCH Comparison (Train: `2010-01-05` to `2023-08-04`, 3,335 days)
- **Massive Leverage Effect:** In `GJR-GARCH(1,1) [skewt]`, `alpha[1] = 0.0000` while **`gamma[1] = +0.1434`**; in `EGARCH(1,1) [skewt]`, **`gamma[1] = -0.1100`** (`arch` sign convention). Negative shocks drive nearly all immediate volatility spikes.
- **In-Sample BIC Winner:** **`EGARCH(1,1) [skewt]`** (`BIC = 8,962.46`, half-life = `24.3` days) vs. `GARCH(1,1) [normal]` (`BIC = 9,165.19`) — over **200 BIC points** improvement from asymmetry + skewed fat tails.
- **Diagnostics:** Standardized residual ARCH-LM(10) *p*-value rose from `≈ 0` to **`0.56–0.70`** across all models; excess kurtosis fell from `13.22` to `1.19–1.55`.

### 3. Out-of-Sample Volatility Forecasting (Test: `2023-08-07` to `2026-12-24`, 834 unseen days)
*(Expanding-window 1-step-ahead forecasts refit every 21 trading days; lower = better)*

| Model | QLIKE ($e_t^2$) | MSE ($e_t^2$) | MAE Vol (%) | QLIKE (Parkinson) |
| :--- | :---: | :---: | :---: | :---: |
| **`GARCH(1,1) [skewt]`** | **`0.5336`** | `3.3449` | `0.4897` | `0.1863` |
| **Random Forest (ML)** | `0.5374` | `3.4154` | `0.4834` | `0.1754` |
| **EWMA ($\lambda = 0.94$)** | `0.5587` | `3.3961` | `0.4715` | **`0.1455`** |
| `EGARCH(1,1) [skewt]` | `0.5704` | **`3.3005`** | `0.4890` | `0.2215` |
| `GJR-GARCH(1,1) [skewt]` | `0.5716` | `3.3547` | `0.4930` | `0.2261` |
| Historical Const. | `0.7543` | `3.6750` | `0.6522` | `0.5231` |
| Ridge (ML) | `0.8645` | `3.4030` | **`0.4629`** | `0.1836` |

- **Key Takeaway:** *In-sample BIC ≠ out-of-sample winner!* Simple `GARCH(1,1) [skewt]` beat asymmetric models on out-of-sample QLIKE, while `EGARCH` led on MSE. All dynamic models significantly outperformed static historical volatility ($DM = -6.79, p < 0.0001$); pairwise differences among top dynamic models were not significant at 5% (echoing Hansen & Lunde, 2005).

### 4. VaR & Expected Shortfall Backtesting (834 unseen days)

| Model | 95% Breaches (Target `5.0%`) | 95% CC *p* | 99% Breaches (Target `1.0%`) | 99% CC *p* | Actual vs. Pred 99% ES |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`GARCH(1,1) [skewt]`** | **`43` (`5.16%`)** | **`0.9670` (PASS)** | **`8` (`0.96%`)** | **`0.9188` (PASS)** | **`-2.965%` vs `-2.832%`** |
| `EGARCH(1,1) [t]` | `35` (`4.20%`) | `0.5006` (PASS) | `9` (`1.08%`) | `0.8834` (PASS) | `-2.569%` vs `-2.125%` |
| `EGARCH(1,1) [skewt]` | `31` (`3.72%`) | `0.1559` (PASS) | `7` (`0.84%`) | `0.8400` (PASS) | `-2.849%` vs `-2.340%` |
| `GJR-GARCH(1,1) [skewt]` | `35` (`4.20%`) | `0.2781` (PASS) | `6` (`0.72%`) | `0.6630` (PASS) | `-3.086%` vs `-2.579%` |
| `RF (ML) [normal]` | `42` (`5.04%`) | `0.9952` (PASS) | `11` (`1.32%`) | `0.5847` (PASS) | `-2.612%` vs `-2.018%` |
| `EWMA [normal]` | `58` (`6.95%`) | `0.0243` (**FAIL**) | `16` (`1.92%`) | `0.0444` (**FAIL**) | `-2.163%` vs `-1.753%` |
| `Hist Const [normal]` | `16` (`1.92%`) | `0.0000` (**FAIL**) | `5` (`0.60%`) | `0.4410` (PASS) | `-3.616%` vs `-2.847%` |

*(Normal-quantile models underprice 99% Expected Shortfall tail losses by ~`0.55–0.60` percentage points per day compared to realized breach losses, whereas `GARCH(1,1) [skewt]` tracks actual tail losses closely!)*

---

## Featured Visualizations

![NIFTY 50 News Impact Curves](reports/figures/08_news_impact_curves.png)
![Out-of-Sample Model Comparison](reports/figures/11_oos_model_comparison.png)
![VaR and Expected Shortfall Backtest](reports/figures/13_var_es_backtest.png)

---

## Project Structure

```text
nifty50-garch-volatility/
├── data/
│   ├── raw/                  # Unmodified Yahoo Finance ^NSEI CSV
│   └── processed/            # Cleaned returns & leak-free OOS forecasts
├── notebooks/                # Executed step-by-step walkthrough notebooks
│   ├── 01_data_collection_and_eda.ipynb
│   ├── 02_stationarity_and_arch_tests.ipynb
│   ├── 03_garch_modeling_and_diagnostics.ipynb
│   ├── 04_forecasting_and_ml_benchmark.ipynb
│   └── 05_var_es_risk_analysis.ipynb
├── src/                      # Modular reusable Python code
│   ├── data_loader.py
│   ├── eda_plots.py
│   ├── diagnostics.py
│   ├── garch_models.py
│   ├── forecasting.py
│   └── risk_metrics.py
├── reports/figures/          # 14 saved publication-ready PNG charts
├── requirements.txt
└── README.md
```

---

## Implementation Roadmap

- [x] **Phase 1:** Environment & project setup
- [x] **Phase 2:** Data collection, cleaning & log-return calculation
- [x] **Phase 3:** Exploratory Data Analysis & stylized facts
- [x] **Phase 4:** Statistical pre-tests (ADF, KPSS, Ljung-Box, ARCH-LM)
- [x] **Phase 5:** Chronological train/test split & baseline models
- [x] **Phase 6:** GARCH, GJR-GARCH & EGARCH fitting and residual diagnostics
- [x] **Phase 7:** Expanding-window out-of-sample forecasting & ML benchmark
- [x] **Phase 8:** VaR, Expected Shortfall & formal backtesting (Kupiec & Christoffersen)
- [x] **Phase 9:** Portfolio polish & final findings summary

---

## Limitations & Future Work
- **Price Index:** `^NSEI` excludes dividends (total return index would add slight dividend drift, minimal impact on daily volatility).
- **Small Lag-1 Residual Autocorrelation:** Standardized residuals showed mild lag-1 serial correlation (`LB(z,10) p ≈ 0.003–0.012`), motivating an `AR(1)` mean equation check.
- **Univariate Focus:** Future extensions could incorporate **India VIX** (`^INDIAVIX`) as an exogenous regressor, **FIGARCH / HAR-RV** for long memory, or **DCC-GARCH** for multi-asset portfolio risk.
- **ML Distribution:** Pairing Random Forest volatility forecasts with **filtered historical simulation (FHS)** or Student-*t* quantiles would fix the Normal-tail underestimate seen in 99% ES.

---

## How to Run Locally

```powershell
# Create & activate virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook
```
