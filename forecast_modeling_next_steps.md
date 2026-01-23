# Forecast Modeling (EC00): Current Implementation + Next Steps

This document is the companion to `train_ec00_forecast.py`. It summarizes what is **actually implemented today** (inputs/outputs/splits/models) and calls out future work explicitly. It assumes the aligned dataset contract described in `ecmwf_alignment_logic.md`.

## 0) Quick usage

- Default run (uses `datasets/aligned_ec00_ec06_supervised.parquet`, writes to `artifacts/run_001`): `python train_ec00_forecast.py`
- Ridge only (avoids the `xgboost` dependency): `python train_ec00_forecast.py --model ridge`
- XGBoost only: `python train_ec00_forecast.py --model xgb`
- Offline inference for one day already present in the parquet: `python train_ec00_forecast.py --model ridge --predict-asof-day 2025-10-09`

## 1) Supervised dataset contract (what the training script consumes)

`train_ec00_forecast.py` trains from a single, already-aligned parquet (default: `datasets/aligned_ec00_ec06_supervised.parquet`). It requires these columns and drops any rows with missing values in them:

- `asof_day` (normalized date)
- `target_issue_day` (normalized date; used for splitting)
- `timestamp` (datetime)
- `lead_hours`
- `x_ec00_prev00`
- `x_ec06`
- `y_ec00` (label; only used for train/val/test evaluation)

Notes:

- The training script does **not** join/align raw runs; timezone policy, horizon filtering, and run selection must be enforced upstream when building the parquet.
- The `target_issue_day = asof_day + 1` relationship is assumed to be true in the dataset but is not validated in the training script.

## 2) Train/val/test splits (implemented)

Splits are time-based by unique `target_issue_day`:

- Rolling windows (default):
  - test = last `--test-days` target days (default 90)
  - val = previous `--val-days` target days (default 90)
  - train = everything earlier
- Explicit cutoffs (optional): pass both `--train-end YYYY-MM-DD` and `--val-end YYYY-MM-DD`
  - train: `target_issue_day <= train_end`
  - val: `train_end < target_issue_day <= val_end`
  - test: `target_issue_day > val_end`

## 3) Features (implemented)

Base features used by ML models:

- `x_ec00_prev00`
- `x_ec06`
- `lead_hours`

Optional safe time features (`--add-time-features`, default enabled):

- `hour_of_day` from `timestamp`
- `day_of_week` from `target_issue_day`
- `month` from `target_issue_day`

All model features are standardized via `StandardScaler` fit **only** on the train split, then applied to val/test and inference.

## 4) Baselines (implemented)

Always computed (and included in outputs):

- `y_hat_persistence = x_ec00_prev00`
- `y_hat_ec06 = x_ec06`
- `y_hat_blend = a*x_ec00_prev00 + (1-a)*x_ec06`

Where `a` is fit once on the training split by least-squares and clipped to `[0, 1]`.

## 5) Models (implemented)

Selected by `--model {ridge,xgb,both}` (default `both`):

- Ridge regression: `sklearn.linear_model.Ridge(alpha=1.0)` -> `y_hat_ridge` (saved to `ridge.joblib`)
- XGBoost regression: `xgboost.XGBRegressor(...)` -> `y_hat_xgb` (saved to `xgb.joblib`)

## 6) Evaluation + artifacts (implemented)

Written to `--out-dir` (default: `artifacts/run_001`):

- `metrics.csv`: MAE/RMSE per split for every prediction column
- `metrics_by_lead.csv`: MAE/RMSE by exact `lead_hours` (val + test)
- `predictions_val.parquet` and `predictions_test.parquet`:
  - `asof_day, target_issue_day, timestamp, lead_hours, y_ec00` + prediction columns
- `run_config.json`: full run configuration, including the chosen feature list and `blend_weight`
- `scaler.joblib`: `StandardScaler` fit on train features (applied to val/test/inference)

Optional plotting (`--make-sample-plots`, default enabled):

- `figures/sample_days/val/day_YYYY-MM-DD.html`
- `figures/sample_days/test/day_YYYY-MM-DD.html`

Plot controls implemented in the script include `--sample-x-axis {lead_hours,timestamp}`, `--n-sample-days`, `--max-lead-hours`, and `--sample-vline-lead-hours` (default 168h).

## 7) Inference (implemented, dataset-backed)

`--predict-asof-day YYYY-MM-DD` produces `predictions_asof_YYYY-MM-DD.parquet` by filtering the same parquet to `asof_day == YYYY-MM-DD` and running the trained model(s).

This is useful for repeatable offline inference, but it is **not** a full production workflow (it does not load raw EC00/EC06 runs or build a new feature grid).

## 8) Next steps (not implemented in `train_ec00_forecast.py` yet)

- Production inference: build features from raw runs for a given `asof_day` (instead of relying on rows already present in the supervised parquet).
- CLI toggles: add `--no-add-time-features` and `--no-make-sample-plots` (defaults are currently on).
- Lead-hour strategy: consider binning `lead_hours` for reporting and/or separate horizon-bucket models if warranted.
- Stronger data QA: explicit checks for `target_issue_day == asof_day + 1`, horizon coverage, duplicate runs, etc., before training.

## 9) Classification variant (implemented in `train_ec00_classification.py`)

This script mirrors the regression training flow but treats the target as **3-class direction**:

- **Target**: `delta = y_ec00 - x_ec00_prev00`
  - `down` if `delta < -threshold`
  - `flat` if `|delta| <= threshold`
  - `up` if `delta > threshold`
- **Threshold**: set via `--flat-threshold` (default `0.1`, intentionally narrow)
- **Models**: `LogisticRegression` + `HistGradientBoostingClassifier`
- **Outputs**: `metrics.csv`, `metrics_by_lead.csv`, `predictions_val.parquet`, `predictions_test.parquet`, `run_config.json`, `scaler.joblib`, and model artifacts

Quick usage:

- Default run: `python train_ec00_classification.py`
- Tighter/looser neutral band: `python train_ec00_classification.py --flat-threshold 0.05`
