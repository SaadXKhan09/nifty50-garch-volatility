"""Isolated out-of-sample experiment: Constant vs. AR(1) mean equations.

Does NOT modify any existing project files, notebooks, CSVs, or figures.
Saves all outputs strictly under experiments/ar1_mean_study/.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from arch import arch_model

from src.data_loader import load_processed_data
from src.forecasting import (
    diebold_mariano_test,
    evaluate_variance_forecasts,
    qlike_loss_series,
)
from src.garch_models import MODEL_SPECS, ModelSpec, chronological_split
from src.risk_metrics import backtest_var_es, compute_var_es_series


def expanding_forecast_with_logging(
    returns: pd.Series,
    train_end_idx: int,
    spec: ModelSpec,
    dist: str,
    mean_spec: str,
    model_label: str,
    refit_every: int = 21,
) -> tuple[pd.DataFrame, list[dict]]:
    """Run leak-free expanding-window 1-step-ahead forecasts & log every refit."""
    r = returns.dropna().sort_index()
    n = len(r)
    test_dates = r.index[train_end_idx:]

    mean_fc = np.empty(len(test_dates), dtype=float)
    var_fc = np.empty(len(test_dates), dtype=float)
    dof_arr = np.full(len(test_dates), np.nan, dtype=float)
    skew_arr = np.full(len(test_dates), np.nan, dtype=float)
    conv_records: list[dict] = []

    if mean_spec == "AR1":
        am = arch_model(
            r, mean="AR", lags=1, vol=spec.vol, p=spec.p, o=spec.o, q=spec.q, dist=dist, rescale=False
        )
    elif mean_spec == "Constant":
        am = arch_model(
            r, mean="Constant", vol=spec.vol, p=spec.p, o=spec.o, q=spec.q, dist=dist, rescale=False
        )
    else:
        raise ValueError(f"Unsupported mean_spec: {mean_spec}")

    block_num = 0
    for block_start in range(train_end_idx, n, refit_every):
        block_end = min(block_start + refit_every, n)
        res = am.fit(last_obs=block_start, disp="off", show_warning=False)

        fit_end_date = res.resid.dropna().index.max()
        fcst_start_date = r.index[block_start]
        if fit_end_date >= fcst_start_date:
            raise RuntimeError(
                f"LOOK-AHEAD DETECTED in {model_label} block {block_num}: "
                f"fit_end={fit_end_date}, fcst_start={fcst_start_date}"
            )

        conv_records.append(
            {
                "Model": model_label,
                "Block": block_num,
                "Fit_End_Date": fit_end_date.strftime("%Y-%m-%d"),
                "Fcst_Start_Date": fcst_start_date.strftime("%Y-%m-%d"),
                "Fcst_End_Date": r.index[block_end - 1].strftime("%Y-%m-%d"),
                "N_Obs": int(res.nobs),
                "Convergence_Flag": int(res.convergence_flag),
                "Converged": bool(res.convergence_flag == 0),
                "Message": str(res.optimization_result.message)
                if hasattr(res, "optimization_result")
                else "",
            }
        )

        # Origin-indexed 1-step-ahead forecasts: origin block_start-1 predicts block_start
        fcast = res.forecast(horizon=1, start=block_start - 1, reindex=False)
        n_block = block_end - block_start

        # Verify first origin matches block_start - 1 strictly
        expected_origin = r.index[block_start - 1]
        if fcast.variance.index[0] != expected_origin:
            raise RuntimeError(
                f"Forecast origin mismatch in {model_label} block {block_num}: "
                f"got {fcast.variance.index[0]}, expected {expected_origin}"
            )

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

        # Manual AR(1) mean sanity check on block 0
        if block_num == 0 and mean_spec == "AR1":
            ar_key = [
                k for k in res.params.index if "[1]" in k and k not in ("alpha[1]", "beta[1]", "gamma[1]")
            ][0]
            manual_mu = float(res.params["Const"] + res.params[ar_key] * r.iloc[block_start - 1])
            if not np.isclose(m_vals[0], manual_mu, atol=1e-6):
                raise RuntimeError(
                    f"Manual AR(1) mean check failed for {model_label}: "
                    f"arch={m_vals[0]:.6f} vs manual={manual_mu:.6f}"
                )

        block_num += 1

    out_df = pd.DataFrame(
        {
            "mean": mean_fc,
            "var": var_fc,
            "vol": np.sqrt(var_fc),
            "dof": dof_arr,
            "skew": skew_arr,
        },
        index=test_dates,
    )
    return out_df, conv_records


def main() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    df = load_processed_data()
    train_df, test_df = chronological_split(df, train_ratio=0.80)
    train_end_idx = len(train_df)
    train_mean = float(train_df["log_ret_pct"].mean())

    # Exact same evaluation targets as Phase 7 (oos_forecasts.csv)
    test_ret = test_df["log_ret_pct"]
    actual_sq_e = (test_ret - train_mean) ** 2
    actual_sq_r = test_ret ** 2
    actual_park = test_df["parkinson_var"]

    print(f"Dataset rows: {len(df)} | Train: {len(train_df)} ({train_df.index.min().date()} to {train_df.index.max().date()})")
    print(f"Test rows:    {len(test_df)} ({test_df.index.min().date()} to {test_df.index.max().date()})")
    print(f"Targets mean: actual_sq_e={actual_sq_e.mean():.4f} | actual_sq_r={actual_sq_r.mean():.4f} | parkinson_var={actual_park.mean():.4f}")

    # Cross-check against existing oos_forecasts.csv read-only
    existing_oos_path = PROJECT_ROOT / "data" / "processed" / "oos_forecasts.csv"
    existing_oos = pd.read_csv(existing_oos_path, index_col="Date", parse_dates=True)
    assert test_df.index.equals(existing_oos.index), "Test dates do not match existing oos_forecasts.csv!"

    pairs = [
        ("GARCH(1,1) [skewt]", "GARCH(1,1)", "skewt", "garch11_skewt"),
        ("GJR-GARCH(1,1) [skewt]", "GJR-GARCH(1,1)", "skewt", "gjr_garch11_skewt"),
        ("EGARCH(1,1) [skewt]", "EGARCH(1,1)", "skewt", "egarch11_skewt"),
        ("EGARCH(1,1) [t]", "EGARCH(1,1)", "t", "egarch11_t"),
    ]

    all_frames: dict[str, tuple[pd.DataFrame, str]] = {}
    all_conv: list[dict] = []
    oos_out = pd.DataFrame(
        {
            "log_ret_pct": test_ret,
            "actual_sq_e": actual_sq_e,
            "actual_sq_r": actual_sq_r,
            "parkinson_var": actual_park,
        },
        index=test_df.index,
    )

    for base_label, spec_key, dist, col_tag in pairs:
        for mean_spec in ["Constant", "AR1"]:
            full_label = f"{base_label} | {mean_spec}"
            print(f"Running {full_label}...")
            fdf, conv = expanding_forecast_with_logging(
                df["log_ret_pct"],
                train_end_idx=train_end_idx,
                spec=MODEL_SPECS[spec_key],
                dist=dist,
                mean_spec=mean_spec,
                model_label=full_label,
                refit_every=21,
            )
            all_frames[full_label] = (fdf, dist)
            all_conv.extend(conv)

            m_tag = "const" if mean_spec == "Constant" else "ar1"
            for c in ["mean", "var", "vol", "dof", "skew"]:
                oos_out[f"{col_tag}_{m_tag}_{c}"] = fdf[c]

            # Sanity verify Constant forecasts reproduce existing oos_forecasts.csv
            if mean_spec == "Constant":
                max_diff = float(np.max(np.abs(fdf["var"] - existing_oos[f"{col_tag}_var"])))
                print(f"  -> Max |var diff| vs existing oos_forecasts.csv: {max_diff:.2e}")

    # Save forecasts & convergence log
    oos_out.to_csv(EXP_DIR / "ar1_oos_forecasts.csv")
    conv_df = pd.DataFrame(all_conv)
    conv_df.to_csv(EXP_DIR / "convergence_log.csv", index=False)

    print("\n=== CONVERGENCE SUMMARY (ALL 320 EXPANDING-WINDOW REFITS) ===")
    conv_summary = conv_df.groupby("Model").agg(
        Total_Refits=("Converged", "count"),
        Converged=("Converged", "sum"),
        Failed=("Converged", lambda s: int((~s).sum())),
        Flags=("Convergence_Flag", lambda s: sorted(s.unique().tolist())),
    )
    print(conv_summary.to_string())

    # Out-of-sample volatility forecast comparison (identical dates & targets)
    var_forecasts = {label: fdf["var"] for label, (fdf, _) in all_frames.items()}
    vol_metrics = evaluate_variance_forecasts(actual_sq_e, actual_park, var_forecasts)
    # Also add QLIKE vs raw r_t^2 and MAE on variance for completeness
    extra_r2 = {}
    extra_mean_fc = {}
    for label, (fdf, _) in all_frames.items():
        extra_r2[label] = round(float(qlike_loss_series(actual_sq_r, fdf["var"]).mean()), 4)
        extra_mean_fc[label] = round(float(fdf["mean"].mean()), 5)
    vol_metrics["QLIKE (r^2)"] = vol_metrics["Model"].map(extra_r2)
    vol_metrics["Mean Fcst Return"] = vol_metrics["Model"].map(extra_mean_fc)
    vol_metrics.to_csv(EXP_DIR / "volatility_metrics_comparison.csv", index=False)

    print("\n=== OUT-OF-SAMPLE VOLATILITY METRICS (N=834, identical dates & targets) ===")
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 220)
    print(vol_metrics.to_string(index=False))

    # Pairwise Diebold-Mariano tests: AR(1) minus Constant
    dm_rows = []
    for base_label, _, _, _ in pairs:
        c_lbl = f"{base_label} | Constant"
        a_lbl = f"{base_label} | AR1"
        for target_name, target_ser in [
            ("QLIKE (e^2)", actual_sq_e),
            ("QLIKE (Parkinson)", actual_park),
            ("MSE (e^2)", None),
        ]:
            if target_ser is not None:
                lc = qlike_loss_series(target_ser, var_forecasts[c_lbl])
                la = qlike_loss_series(target_ser, var_forecasts[a_lbl])
            else:
                lc = (actual_sq_e - var_forecasts[c_lbl]) ** 2
                la = (actual_sq_e - var_forecasts[a_lbl]) ** 2
            dm_stat, pval = diebold_mariano_test(la, lc, max_lag=5)
            diff = float((la - lc).mean())
            verdict = (
                "AR(1) Better (p<0.05)"
                if (pval < 0.05 and diff < 0)
                else ("Const Better (p<0.05)" if (pval < 0.05 and diff > 0) else "No sig. diff")
            )
            dm_rows.append(
                {
                    "Family": base_label,
                    "Loss": target_name,
                    "Mean Δ(AR1 - Const)": round(diff, 5),
                    "DM Stat": round(dm_stat, 3),
                    "p-value": round(pval, 4),
                    "Verdict (5%)": verdict,
                }
            )
    dm_df = pd.DataFrame(dm_rows)
    dm_df.to_csv(EXP_DIR / "dm_pairwise_tests.csv", index=False)
    print("\n=== PAIRWISE DIEBOLD-MARIANO TESTS: AR(1) vs CONSTANT ===")
    print(dm_df.to_string(index=False))

    # VaR & ES backtests at 95% and 99%
    bt95_rows, bt99_rows = [], []
    for label, (fdf, dist) in all_frames.items():
        dof_s = fdf["dof"] if dist in ("t", "skewt") else None
        skew_s = fdf["skew"] if dist == "skewt" else None
        v95, e95 = compute_var_es_series(fdf["mean"], fdf["vol"], 0.05, dist, dof_s, skew_s)
        v99, e99 = compute_var_es_series(fdf["mean"], fdf["vol"], 0.01, dist, dof_s, skew_s)
        bt95_rows.append(backtest_var_es(label, test_ret, v95, e95, 0.05))
        bt99_rows.append(backtest_var_es(label, test_ret, v99, e99, 0.01))

    bt95_df = pd.DataFrame(bt95_rows)
    bt99_df = pd.DataFrame(bt99_rows)
    bt95_df.to_csv(EXP_DIR / "var_es_backtest_95.csv", index=False)
    bt99_df.to_csv(EXP_DIR / "var_es_backtest_99.csv", index=False)

    print("\n=== 95% VaR & ES BACKTEST (Target=5.00%, Expected=41.7) ===")
    print(bt95_df.drop(columns=["Basel Zone"]).to_string(index=False))
    print("\n=== 99% VaR & ES BACKTEST (Target=1.00%, Expected=8.3) ===")
    print(bt99_df.to_string(index=False))

    print(f"\nAll experimental outputs saved cleanly to: {EXP_DIR}")


if __name__ == "__main__":
    main()
