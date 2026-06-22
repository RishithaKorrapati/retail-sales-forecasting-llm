"""
Phase 2: Baseline Forecasting
- ARIMA baseline on retail sales data
- Prophet baseline
- Saves MAE, RMSE metrics for comparison with LLM later
"""

import pandas as pd
import numpy as np
import json
import os
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROCESSED_DIR = "data/processed"
RESULTS_DIR   = "outputs/results"
os.makedirs(RESULTS_DIR, exist_ok=True)


# ── Metrics ────────────────────────────────────────────────────────────────
def compute_metrics(y_true, y_pred, model_name: str) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((np.array(y_true) - np.array(y_pred))
                          / np.array(y_true))) * 100
    print(f"  {model_name:20s} → MAE: {mae:,.1f} | RMSE: {rmse:,.1f} | MAPE: {mape:.2f}%")
    return {"model": model_name, "MAE": round(mae, 2),
            "RMSE": round(rmse, 2), "MAPE": round(mape, 2)}


# ── ARIMA baseline ─────────────────────────────────────────────────────────
def run_arima_baseline(df: pd.DataFrame,
                       n_test_weeks: int = 8) -> dict:
    """
    Per-store ARIMA(1,1,1) rolling forecast, aggregate results.
    """
    all_true, all_pred = [], []

    # Weekly aggregation per store
    df["Week"] = df["Date"].dt.to_period("W")
    weekly = (df.groupby(["Store", "Week"])["Sales"]
                .sum()
                .reset_index()
                .sort_values(["Store", "Week"]))

    for store_id, grp in weekly.groupby("Store"):
        sales = grp["Sales"].values
        if len(sales) < n_test_weeks + 20:
            continue

        train_sales = sales[:-n_test_weeks]
        test_sales  = sales[-n_test_weeks:]

        preds = []
        history = list(train_sales)
        for _ in range(n_test_weeks):
            try:
                model = ARIMA(history, order=(1, 1, 1))
                fit   = model.fit()
                yhat  = fit.forecast(steps=1)[0]
            except Exception:
                yhat  = history[-1]          # fallback: naive
            preds.append(max(0, yhat))
            history.append(test_sales[len(preds) - 1])

        all_true.extend(test_sales.tolist())
        all_pred.extend(preds)

    return compute_metrics(all_true, all_pred, "ARIMA(1,1,1)")


# ── Naive seasonal baseline (week-ago) ────────────────────────────────────
def run_naive_baseline(df: pd.DataFrame,
                       n_test_weeks: int = 8) -> dict:
    """Predict next week = same week last year (seasonal naive)."""
    df["Week"] = df["Date"].dt.to_period("W")
    weekly = (df.groupby(["Store", "Week"])["Sales"]
                .sum()
                .reset_index()
                .sort_values(["Store", "Week"]))

    all_true, all_pred = [], []
    for _, grp in weekly.groupby("Store"):
        sales = grp["Sales"].values
        if len(sales) < n_test_weeks + 52:
            continue
        # Predict using value from 52 weeks ago
        for i in range(len(sales) - n_test_weeks, len(sales)):
            all_true.append(sales[i])
            all_pred.append(sales[i - 52])

    return compute_metrics(all_true, all_pred, "Seasonal Naive")


# ── Prophet baseline ───────────────────────────────────────────────────────
def run_prophet_baseline(df: pd.DataFrame,
                         n_test_weeks: int = 8) -> dict:
    try:
        from prophet import Prophet
    except ImportError:
        print("  Prophet not installed — skipping. Run: pip install prophet")
        return {"model": "Prophet", "MAE": None, "RMSE": None, "MAPE": None}

    df["Week"] = df["Date"].dt.to_period("W")
    weekly = (df.groupby(["Store", "Week"])["Sales"]
                .sum()
                .reset_index()
                .sort_values(["Store", "Week"]))
    weekly["ds"] = weekly["Week"].dt.to_timestamp()
    weekly["y"]  = weekly["Sales"]

    all_true, all_pred = [], []
    for _, grp in weekly.groupby("Store"):
        grp = grp[["ds", "y"]].reset_index(drop=True)
        if len(grp) < n_test_weeks + 20:
            continue
        train = grp.iloc[:-n_test_weeks]
        test  = grp.iloc[-n_test_weeks:]

        m = Prophet(weekly_seasonality=False, daily_seasonality=False,
                    yearly_seasonality=True, uncertainty_samples=0)
        m.fit(train)
        future   = m.make_future_dataframe(periods=n_test_weeks, freq="W")
        forecast = m.predict(future)
        preds    = forecast["yhat"].iloc[-n_test_weeks:].values

        all_true.extend(test["y"].tolist())
        all_pred.extend([max(0, p) for p in preds])

    return compute_metrics(all_true, all_pred, "Prophet")


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Phase 2 — Baseline Models")
    print("=" * 60)

    df = pd.read_csv(f"{PROCESSED_DIR}/sales_features.csv",
                     parse_dates=["Date"])
    print(f"\nLoaded {len(df):,} rows | {df['Store'].nunique()} stores\n")

    print("Running baselines …")
    results = []
    results.append(run_naive_baseline(df))
    results.append(run_arima_baseline(df))
    results.append(run_prophet_baseline(df))

    # Save results
    out_path = f"{RESULTS_DIR}/baseline_metrics.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Baseline metrics saved → {out_path}")
    print("\nNext step: Fine-tune QLoRA model (Phase 3)")


if __name__ == "__main__":
    main()
