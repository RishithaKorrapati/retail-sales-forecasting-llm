"""
Phase 1: Data Preparation — Real Rossmann Dataset
- Loads train.csv + store.csv from rossmann-store-sales/
- Cleans and preprocesses
- Converts time-series into text sequences for LLM fine-tuning
- Saves processed data for baseline and LLM training
"""

import pandas as pd
import numpy as np
import json
import os

# ── Paths ──────────────────────────────────────────────────────────────────
RAW_DIR       = "rossmann-store-sales"       # folder with downloaded CSVs
PROCESSED_DIR = "data/processed"
os.makedirs(PROCESSED_DIR, exist_ok=True)


# ── 1. Load real Rossmann data ─────────────────────────────────────────────
def load_rossmann_data() -> pd.DataFrame:
    train_path = f"{RAW_DIR}/train.csv"
    store_path = f"{RAW_DIR}/store.csv"

    print(f"  Loading {train_path} …")
    train = pd.read_csv(train_path, parse_dates=["Date"],
                        dtype={"StateHoliday": str})

    print(f"  Loading {store_path} …")
    store = pd.read_csv(store_path)

    # Merge store metadata
    df = train.merge(store, on="Store", how="left")

    # Keep only open stores with Sales > 0
    df = df[(df["Open"] == 1) & (df["Sales"] > 0)].copy()

    # Add time features
    df["Month"]      = df["Date"].dt.month
    df["Year"]       = df["Date"].dt.year
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    print(f"  Rows: {len(df):,} | Stores: {df['Store'].nunique()} "
          f"| Date range: {df['Date'].min().date()} → {df['Date'].max().date()}")
    return df


# ── 2. Feature engineering ─────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Sales_lag1"]   = df.groupby("Store")["Sales"].shift(1)
    df["Sales_lag7"]   = df.groupby("Store")["Sales"].shift(7)
    df["Sales_roll7"]  = df.groupby("Store")["Sales"].transform(
                             lambda x: x.shift(1).rolling(7).mean())
    df["Sales_roll30"] = df.groupby("Store")["Sales"].transform(
                             lambda x: x.shift(1).rolling(30).mean())
    df = df.dropna().reset_index(drop=True)
    return df


# ── 3. Convert to LLM text sequences ──────────────────────────────────────
def make_text_sequences(df: pd.DataFrame,
                        window: int = 8,
                        horizon: int = 1,
                        max_stores: int = 50) -> list[dict]:
    """
    Sliding window over weekly aggregated sales → text prompt/completion.

    Example prompt:
      Store 3 (Type A, Assortment: basic) weekly sales history (units):
      Week 1: 42,100, Week 2: 43,500, ..., Week 8: 44,000.
      Promo active: Yes. Month: 6.
      Predict Week 9 sales:

    Completion:
      46,200
    """
    # Aggregate daily → weekly
    df["Week"] = df["Date"].dt.to_period("W")
    weekly = (df.groupby(["Store", "Week"])
                .agg(Sales    = ("Sales",    "sum"),
                     Promo    = ("Promo",    "max"),
                     Month    = ("Month",    "first"),
                     StoreType= ("StoreType","first"),
                     Assortment=("Assortment","first"))
                .reset_index()
                .sort_values(["Store", "Week"]))

    # Limit stores to keep training time reasonable
    stores = weekly["Store"].unique()[:max_stores]
    weekly = weekly[weekly["Store"].isin(stores)]

    sequences = []
    for store_id, grp in weekly.groupby("Store"):
        grp   = grp.reset_index(drop=True)
        sales = grp["Sales"].tolist()
        stype = grp["StoreType"].iloc[0]
        assrt = grp["Assortment"].iloc[0]

        for i in range(window, len(sales) - horizon + 1):
            hist   = sales[i - window: i]
            target = sales[i: i + horizon][0]
            promo  = grp.loc[i, "Promo"]
            month  = grp.loc[i, "Month"]

            hist_str = ", ".join(
                [f"Week {j+1}: {v:,}" for j, v in enumerate(hist)]
            )
            prompt = (
                f"Store {store_id} (Type {stype}, Assortment: {assrt}) "
                f"weekly sales history (units):\n"
                f"{hist_str}.\n"
                f"Promo active: {'Yes' if promo else 'No'}. "
                f"Month: {month}.\n"
                f"Predict Week {window + 1} sales:"
            )
            completion = f" {target:,}"

            sequences.append({
                "prompt":     prompt,
                "completion": completion,
                "store":      int(store_id),
                "target":     int(target),
            })

    return sequences


# ── 4. Train / val / test split (time-based) ───────────────────────────────
def split_sequences(sequences: list[dict],
                    train_ratio: float = 0.7,
                    val_ratio:   float = 0.15):
    n     = len(sequences)
    t_end = int(n * train_ratio)
    v_end = int(n * (train_ratio + val_ratio))
    return sequences[:t_end], sequences[t_end:v_end], sequences[v_end:]


# ── 5. Save JSONL (MLX-LM fine-tuning format) ─────────────────────────────
def save_jsonl(sequences: list[dict], path: str):
    with open(path, "w") as f:
        for seq in sequences:
            record = {"text": seq["prompt"] + seq["completion"]}
            f.write(json.dumps(record) + "\n")
    print(f"  Saved {len(sequences):,} records → {path}")


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Retail Forecasting — Data Preparation (Rossmann)")
    print("=" * 60)

    # 1. Load real data
    print("\n[1/4] Loading Rossmann dataset …")
    df = load_rossmann_data()

    # 2. Feature engineering
    print("\n[2/4] Engineering features …")
    df_feat = engineer_features(df)
    df_feat.to_csv(f"{PROCESSED_DIR}/sales_features.csv", index=False)
    print(f"  Feature columns: {list(df_feat.columns)}")

    # 3. Text sequences
    print("\n[3/4] Converting to LLM text sequences (top 50 stores) …")
    sequences = make_text_sequences(df_feat, window=8, horizon=1, max_stores=50)
    print(f"  Total sequences: {len(sequences):,}")
    print(f"\n  Sample prompt:\n{'─'*55}")
    print(sequences[0]["prompt"])
    print(f"  → Completion: {sequences[0]['completion']}")
    print("─" * 55)

    # 4. Split & save
    print("\n[4/4] Splitting and saving …")
    train, val, test = split_sequences(sequences)
    save_jsonl(train, f"{PROCESSED_DIR}/train.jsonl")
    save_jsonl(val,   f"{PROCESSED_DIR}/val.jsonl")
    save_jsonl(test,  f"{PROCESSED_DIR}/test.jsonl")

    with open(f"{PROCESSED_DIR}/test_meta.json", "w") as f:
        json.dump(test, f, indent=2)

    print("\n✅ Data preparation complete!")
    print(f"   Train: {len(train):,} | Val: {len(val):,} | Test: {len(test):,}")


if __name__ == "__main__":
    main()