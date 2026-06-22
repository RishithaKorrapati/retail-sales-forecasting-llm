# Retail Sales Forecasting: Fine-Tuned LLM vs ARIMA

Can a language model learn to forecast sales just by reading numbers as text?

This project fine-tunes a small LLM (**Qwen2.5-1.5B**) using **QLoRA** to predict next
week's store sales, and compares it against **ARIMA**, a classical forecasting method —
using real retail data from 1,115 stores.

## Result

| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| ARIMA(1,1,1) | 3,790.6 | **4,846.6** | **9.96%** |
| QLoRA Qwen2.5-1.5B | **3,677.8** | 6,219.5 | 11.41% |

The fine-tuned LLM has a **lower average error** than ARIMA, but ARIMA is more
**consistent** — it makes fewer big mistakes.

![Model comparison](outputs/plots/model_comparison.png)

## How It Works

The model reads 8 weeks of a store's sales as plain text, and learns to predict week 9:

```
Store 2 weekly sales history (units):
Week 1: 19,247, Week 2: 23,924, ..., Week 8: 34,311.
Promo active: No. Month: 4.
Predict Week 9 sales: 18,340
```

Unlike most "LLM + forecasting" projects that use an LLM to summarize someone else's
prediction, here the **LLM's weights are fine-tuned to do the forecasting itself.**

## Dataset

[Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales/data) —
real daily sales from 1,115 German drugstores, 2013–2015.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install mlx mlx-lm
```

Download the dataset and place `train.csv` + `store.csv` in `rossmann-store-sales/`.

## Run It

```bash
python3 prepare_data.py     # Build training data
python3 baseline.py          # Run ARIMA baseline
python3 finetune_qlora.py    # Fine-tune the LLM (~20-40 min)
python3 evaluate.py          # Compare results + generate charts
```

## Tech Stack

Python · pandas · MLX / mlx-lm · Qwen2.5-1.5B · QLoRA · statsmodels (ARIMA) ·
scikit-learn · matplotlib
