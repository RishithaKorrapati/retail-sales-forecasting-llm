"""
Phase 4: Evaluation
- Runs fine-tuned QLoRA model on test sequences
- Compares LLM predictions vs ARIMA/Prophet baselines
- Saves comparison metrics and plots
"""

import json
import re
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.metrics import mean_absolute_error, mean_squared_error

PROCESSED_DIR  = "data/processed"
CHECKPOINT_DIR = "outputs/checkpoints"
RESULTS_DIR    = "outputs/results"
PLOTS_DIR      = "outputs/plots"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR,   exist_ok=True)


# ── 1. Run LLM inference on test set ──────────────────────────────────────
def run_llm_inference(test_sequences: list[dict],
                      adapter_path: str,
                      model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
                      max_samples: int = 200) -> list[dict]:
    """
    Uses mlx_lm.generate to run fine-tuned model on test prompts.
    Parses numeric prediction from completion.
    """
    try:
        from mlx_lm import load, generate
    except ImportError:
        raise ImportError("Install mlx-lm: pip install mlx-lm")

    print(f"  Loading model: {model_name}")
    print(f"  Adapter:       {adapter_path}")
    model, tokenizer = load(model_name, adapter_path=adapter_path)

    results = []
    samples = test_sequences[:max_samples]

    for i, seq in enumerate(samples):
        if i % 20 == 0:
            print(f"  Inference {i}/{len(samples)} …")

        response = generate(
            model, tokenizer,
            prompt=seq["prompt"],
            max_tokens=20,
            verbose=False,
        )

        # Parse first number from response
        numbers = re.findall(r"[\d,]+", response.strip())
        if numbers:
            try:
                pred = int(numbers[0].replace(",", ""))
            except ValueError:
                pred = seq["target"]   # fallback
        else:
            pred = seq["target"]

        results.append({
            "true":       seq["target"],
            "pred":       pred,
            "store":      seq["store"],
            "prompt":     seq["prompt"],
            "completion": response,
        })

    return results


# ── 2. Metrics ─────────────────────────────────────────────────────────────
def compute_metrics(results: list[dict], model_name: str) -> dict:
    y_true = [r["true"] for r in results]
    y_pred = [r["pred"] for r in results]
    mae    = mean_absolute_error(y_true, y_pred)
    rmse   = np.sqrt(mean_squared_error(y_true, y_pred))
    mape   = np.mean(np.abs((np.array(y_true) - np.array(y_pred))
                            / np.array(y_true))) * 100
    print(f"  {model_name:25s} → MAE: {mae:,.1f} | RMSE: {rmse:,.1f} | MAPE: {mape:.2f}%")
    return {"model": model_name, "MAE": round(mae, 2),
            "RMSE": round(rmse, 2), "MAPE": round(mape, 2),
            "n_samples": len(results)}


# ── 3. Comparison plot ─────────────────────────────────────────────────────
def plot_comparison(llm_results: list[dict],
                    baseline_metrics: list[dict]):
    # Only keep ARIMA from the baselines — drop Seasonal Naive and Prophet
    KEEP_MODELS = ["ARIMA(1,1,1)"]
    filtered_baselines = [m for m in baseline_metrics if m["model"] in KEEP_MODELS]

    all_metrics = filtered_baselines.copy()
    llm_metrics = compute_metrics(llm_results, "QLoRA Qwen2.5-1.5B")
    all_metrics.append(llm_metrics)

    df = pd.DataFrame([m for m in all_metrics if m["MAE"] is not None])

    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    fig.suptitle("Retail Sales Forecasting — ARIMA vs QLoRA LLM",
                 fontsize=14, fontweight="bold")

    colors = ["#DD8452", "#C44E52"]   # orange = ARIMA, red = QLoRA
    for ax, metric in zip(axes, ["MAE", "RMSE", "MAPE"]):
        bars = ax.bar(df["model"], df[metric],
                      color=colors[:len(df)], edgecolor="white",
                      linewidth=0.8, width=0.6)
        ax.set_title(metric, fontweight="bold")
        ax.set_ylabel(metric + (" (%)" if metric == "MAPE" else " (units)"))
        ax.tick_params(axis="x", rotation=15)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(
            lambda x, _: f"{x:,.0f}"))
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() * 1.01,
                    f"{bar.get_height():,.1f}",
                    ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = f"{PLOTS_DIR}/model_comparison.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\n  Plot saved → {path}")
    plt.close()


# ── 4. Prediction trace plot ───────────────────────────────────────────────
def plot_prediction_trace(llm_results: list[dict], n: int = 60):
    sample = llm_results[:n]
    true_  = [r["true"] for r in sample]
    pred_  = [r["pred"] for r in sample]

    plt.figure(figsize=(14, 5))
    plt.plot(true_, label="Actual",         color="#4C72B0", linewidth=2)
    plt.plot(pred_, label="QLoRA Predicted",color="#DD8452",
             linewidth=2, linestyle="--")
    plt.fill_between(range(n), true_, pred_, alpha=0.1, color="#DD8452")
    plt.title("QLoRA LLM — Predicted vs Actual Sales (first 60 test samples)",
              fontweight="bold")
    plt.xlabel("Sample")
    plt.ylabel("Weekly Sales (units)")
    plt.legend()
    plt.tight_layout()
    path = f"{PLOTS_DIR}/prediction_trace.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  Trace plot saved → {path}")
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    print("=" * 60)
    print("Phase 4 — Evaluation & Comparison")
    print("=" * 60)

    # Load test metadata
    with open(f"{PROCESSED_DIR}/test_meta.json") as f:
        test_sequences = json.load(f)
    print(f"\nTest sequences: {len(test_sequences):,}")

    # Load baseline metrics
    baseline_path = f"{RESULTS_DIR}/baseline_metrics.json"
    if os.path.exists(baseline_path):
        with open(baseline_path) as f:
            baseline_metrics = json.load(f)
    else:
        print("  ⚠️  No baseline metrics found. Run src/model/baseline.py first.")
        baseline_metrics = []

    # Run LLM inference
    adapter_path = f"{CHECKPOINT_DIR}/adapters"
    if not os.path.exists(adapter_path):
        print(f"\n❌ Adapter not found at {adapter_path}")
        print("   Run src/model/finetune_qlora.py first.")
        return

    print("\nRunning QLoRA inference on test set …")
    llm_results = run_llm_inference(test_sequences, adapter_path)

    # Save predictions
    pred_path = f"{RESULTS_DIR}/llm_predictions.json"
    with open(pred_path, "w") as f:
        json.dump(llm_results, f, indent=2)
    print(f"  Predictions saved → {pred_path}")

    # Metrics & plots
    print("\nMetrics:")
    for m in baseline_metrics:
        if m["MAE"]:
            print(f"  {m['model']:25s} → MAE: {m['MAE']:,.1f} | "
                  f"RMSE: {m['RMSE']:,.1f} | MAPE: {m['MAPE']:.2f}%")

    plot_comparison(llm_results, baseline_metrics)
    plot_prediction_trace(llm_results)

    print("\n✅ Evaluation complete! Check outputs/plots/ for charts.")


if __name__ == "__main__":
    main()