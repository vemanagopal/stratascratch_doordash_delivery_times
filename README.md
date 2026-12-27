# DoorDash Delivery Time Analysis

This project explores DoorDash order data and compares regression models for
predicting delivery duration.

## Overview

The main notebook:

- Loads and profiles the order-level dataset.
- Calculates delivery duration from order creation to actual delivery.
- Removes orders that span multiple calendar days.
- Explores feature distributions and correlations.
- Engineers calendar features from the order timestamp.
- Trains and compares XGBoost and LightGBM regressors.
- Uses feature importance and SHAP plots to interpret model predictions.

## Dataset

The analysis uses `historical_data.csv`, which contains order, store, delivery,
and dasher-availability information.

- **Raw records:** 197,428
- **Analysis records:** 191,456 same-day orders
- **Analysis period:** January 21–February 18, 2015
- **Target:** `delivery_duration`, measured in seconds from order creation to
  actual delivery

The notebook excludes records where `created_at` and `actual_delivery_time`
fall on different calendar days. It also drops rows with missing target
values and removes several features during feature selection.

## Project Structure

```text
stratascratch_doordash_delivery_times/
├── doordash_delivery_times.ipynb  # Data analysis and model training
├── historical_data.csv            # Source dataset
├── pyproject.toml                 # Python requirements
├── uv.lock                         # Locked dependency versions
└── README.md
```

## Setup

This project requires Python 3.12 or later and uses
[uv](https://docs.astral.sh/uv/) for dependency management.

```bash
git clone https://github.com/vemanagopal/stratascratch_doordash_delivery_times.git
cd stratascratch_doordash_delivery_times
uv sync
```

The environment includes the packages needed for the notebook, including
pandas, XGBoost, LightGBM, scikit-learn, SHAP, matplotlib, seaborn, and
plotly.

## Running the Analysis

Open `doordash_delivery_times.ipynb` in VS Code or Jupyter and select the
project's `.venv` kernel. Run the cells from top to bottom.

The notebook currently contains a machine-specific CSV path in its import
cell. If the import fails, replace that path with:

```python
pd.read_csv("historical_data.csv")
```

The notebook uses an 80/20 train-test split. Because the split does not set a
random seed, repeated runs can produce slightly different metrics.

## Model Results

The saved notebook run compares the following test-set results:

| Model | Test RMSE (seconds) | Test R² |
| --- | ---: | ---: |
| XGBoost | 916.50 | 0.329 |
| LightGBM | 923.84 | 0.318 |

In this run, XGBoost produced the lower test RMSE and the higher test R².
These values are baseline results from the notebook's default model
configuration, not a tuned production benchmark.

## Methods

The notebook derives `year`, `month`, `week`, `day_of_week`, `hour`, and
`minute` features from `created_at`. It then trains XGBoost and LightGBM
regressors and evaluates them with RMSE and R². SHAP and feature-importance
outputs are used to inspect which inputs contribute most to predictions.
