"""Data download, validation, cleaning, and return calculation for NIFTY 50."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

DEFAULT_TICKER = "^NSEI"
DEFAULT_START_DATE = "2010-01-01"
DEFAULT_RAW_FILENAME = "nifty50_raw.csv"
DEFAULT_PROCESSED_FILENAME = "nifty50_returns.csv"


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Flatten MultiIndex columns produced by newer versions of yfinance."""
    cleaned = df.copy()
    if isinstance(cleaned.columns, pd.MultiIndex):
        cleaned.columns = [str(col[0]).strip() for col in cleaned.columns]
    else:
        cleaned.columns = [str(col).strip() for col in cleaned.columns]
    return cleaned


def download_nifty50_data(
    ticker: str = DEFAULT_TICKER,
    start_date: str = DEFAULT_START_DATE,
    end_date: Optional[str] = None,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Download historical daily NIFTY 50 OHLCV data via yfinance and save raw CSV.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol (default: ``'^NSEI'``).
    start_date : str
        Inclusive start date in ``'YYYY-MM-DD'`` format.
    end_date : str, optional
        Exclusive end date in ``'YYYY-MM-DD'`` format. If ``None``, fetches up
        to the latest available trading day.
    output_path : Path, optional
        Where to save the raw CSV. Defaults to ``data/raw/nifty50_raw.csv``.

    Returns
    -------
    pd.DataFrame
        Raw daily OHLCV DataFrame indexed by ``Date``.
    """
    import yfinance as yf

    df = yf.download(
        tickers=ticker,
        start=start_date,
        end=end_date,
        interval="1d",
        auto_adjust=False,
        progress=False,
    )

    if df.empty:
        raise ValueError(
            f"No data returned for ticker '{ticker}'. "
            "Check your internet connection or try a manual CSV from niftyindices.com."
        )

    df = _flatten_columns(df)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"

    save_path = Path(output_path) if output_path else RAW_DATA_DIR / DEFAULT_RAW_FILENAME
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path)
    return df


def inspect_data_quality(df: pd.DataFrame) -> dict:
    """Summarize common data-quality issues before cleaning."""
    price_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close"] if c in df.columns]
    missing_counts = df[price_cols].isna().sum().to_dict()
    duplicate_dates = int(df.index.duplicated().sum())
    non_positive_close = int((df["Close"] <= 0).sum()) if "Close" in df.columns else 0

    invalid_ohlc = 0
    if {"Open", "High", "Low", "Close"}.issubset(df.columns):
        invalid_ohlc = int(
            (
                (df["High"] < df["Low"])
                | (df["High"] < df["Close"])
                | (df["High"] < df["Open"])
                | (df["Low"] > df["Close"])
                | (df["Low"] > df["Open"])
            ).sum()
        )

    zero_volume_days = int((df["Volume"] == 0).sum()) if "Volume" in df.columns else 0

    return {
        "total_rows": int(len(df)),
        "start_date": df.index.min().strftime("%Y-%m-%d"),
        "end_date": df.index.max().strftime("%Y-%m-%d"),
        "missing_price_values": missing_counts,
        "duplicate_dates": duplicate_dates,
        "non_positive_close": non_positive_close,
        "invalid_ohlc_rows": invalid_ohlc,
        "zero_volume_days": zero_volume_days,
    }


def clean_and_compute_returns(
    raw_df: pd.DataFrame,
    price_col: str = "Close",
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Clean raw OHLCV data and compute returns and variance proxies.

    Computes:
    - ``simple_ret_pct``: 100 * (P_t / P_{t-1} - 1)
    - ``log_ret_pct``: 100 * ln(P_t / P_{t-1})  [primary GARCH target]
    - ``squared_ret``: log_ret_pct ** 2  [noisy daily variance proxy]
    - ``abs_ret``: |log_ret_pct|
    - ``parkinson_var``: (1 / (4 * ln(2))) * (100 * ln(High / Low)) ** 2
      [intraday range-based variance proxy when High/Low are valid]
    """
    df = _flatten_columns(raw_df)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"

    # Sort chronologically and drop duplicate dates (keep last record)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # Ensure numeric types for core columns
    numeric_cols = [c for c in ["Open", "High", "Low", "Close", "Adj Close", "Volume"] if c in df.columns]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if price_col not in df.columns:
        raise KeyError(f"Column '{price_col}' not found. Available columns: {list(df.columns)}")

    # Drop rows with missing or non-positive closing price (never forward-fill holidays blindly)
    df = df.dropna(subset=[price_col]).copy()
    df = df[df[price_col] > 0].copy()

    # Returns scaled by 100 for numerical stability during GARCH MLE
    price_ratio = df[price_col] / df[price_col].shift(1)
    df["simple_ret_pct"] = 100.0 * (price_ratio - 1.0)
    df["log_ret_pct"] = 100.0 * np.log(price_ratio)
    df["squared_ret"] = df["log_ret_pct"] ** 2
    df["abs_ret"] = df["log_ret_pct"].abs()

    # Intraday range-based Parkinson variance proxy (same daily %^2 units)
    if {"High", "Low"}.issubset(df.columns):
        valid_range = (df["High"] > 0) & (df["Low"] > 0) & (df["High"] >= df["Low"])
        hl_log_pct = np.where(valid_range, 100.0 * np.log(df["High"] / df["Low"]), np.nan)
        df["parkinson_var"] = (hl_log_pct ** 2) / (4.0 * np.log(2.0))
        df["parkinson_vol"] = np.sqrt(df["parkinson_var"])

    # Drop the very first row whose return is NaN because there is no P_{t-1}
    df = df.dropna(subset=["log_ret_pct"]).copy()

    save_path = (
        Path(output_path) if output_path else PROCESSED_DATA_DIR / DEFAULT_PROCESSED_FILENAME
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path)
    return df


def load_raw_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the saved raw NIFTY 50 CSV from disk."""
    csv_path = Path(path) if path else RAW_DATA_DIR / DEFAULT_RAW_FILENAME
    return pd.read_csv(csv_path, index_col="Date", parse_dates=True)


def load_processed_data(path: Optional[Path] = None) -> pd.DataFrame:
    """Load the cleaned NIFTY 50 returns CSV from disk."""
    csv_path = Path(path) if path else PROCESSED_DATA_DIR / DEFAULT_PROCESSED_FILENAME
    return pd.read_csv(csv_path, index_col="Date", parse_dates=True)


if __name__ == "__main__":
    raw = download_nifty50_data()
    quality = inspect_data_quality(raw)
    print("Raw Data Quality Summary:")
    for key, value in quality.items():
        print(f"  {key}: {value}")

    processed = clean_and_compute_returns(raw)
    print(f"\nProcessed rows saved: {len(processed)}")
    print(
        f"Date range: {processed.index.min().strftime('%Y-%m-%d')} "
        f"to {processed.index.max().strftime('%Y-%m-%d')}"
    )
    print(f"Mean daily log return (%): {processed['log_ret_pct'].mean():.4f}")
    print(f"Std dev daily log return (%): {processed['log_ret_pct'].std():.4f}")
    print(f"Min / Max daily log return (%): {processed['log_ret_pct'].min():.2f} / {processed['log_ret_pct'].max():.2f}")
