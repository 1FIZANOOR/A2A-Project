# Delta Forecast Modeling & Reporting (EC00): Technical Appendix

This document is the companion to `train_ec00_delta_forecast.py`. It describes the **delta-forecast** training outputs and the **reporting** to present results in a single HTML report (Plotly tables + charts). It is intentionally a full technical appendix for auditability and reproducibility.

> **Scope:** delta forecasts only. All metrics, tables, and plots are computed on `y_delta` (not EC00 levels).

---

## 0) Quick usage

- Default run (uses `datasets/aligned_ec00_ec06_supervised.parquet`, writes to `artifacts/run_delta_001`):
  - `python train_ec00_delta_forecast.py`
- Ridge only (avoids `xgboost` dependency):
  - `python train_ec00_delta_forecast.py --model ridge`
- XGBoost only:
  - `python train_ec00_delta_forecast.py --model xgb`
- Offline inference for one day already present in the parquet:
  - `python train_ec00_delta_forecast.py --model ridge --predict-asof-day 2025-10-09`

---

## 1) Supervised dataset contract (what the training script consumes)

`train_ec00_delta_forecast.py` trains from a single, already-aligned parquet (default: `datasets/aligned_ec00_ec06_supervised.parquet`). It **requires** these columns and drops any rows missing them:

- `asof_day` (normalized date)
- `target_issue_day` (normalized date; used for splitting)
- `timestamp` (datetime)
- `lead_hours`
- `x_ec00_prev00`
- `x_ec06`
- `y_ec00` (level label, used to form `y_delta`)

**Delta target definition (implemented):**

- `y_delta = y_ec00 - x_ec00_prev00`

> The training script optionally validates `target_issue_day == asof_day + 1` with `--check-target-shift` (enabled by default).

---

## 2) Train/val/test splits (implemented)

Splits are time-based by unique `target_issue_day`:

- **Rolling windows (default):**
  - test = last `--test-days` target days (default 90)
  - val = previous `--val-days` target days (default 90)
  - train = everything earlier
- **Explicit cutoffs (optional):** pass both `--train-end YYYY-MM-DD` and `--val-end YYYY-MM-DD`
  - train: `target_issue_day <= train_end`
  - val: `train_end < target_issue_day <= val_end`
  - test: `target_issue_day > val_end`

---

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

---

## 4) Baselines (implemented)

Always computed and included in outputs:

- `y_hat_persistence = 0.0` (no change vs prior EC00)
- `y_hat_ec06 = x_ec06 - x_ec00_prev00`
- `y_hat_blend = (1 - a) * (x_ec06 - x_ec00_prev00)`

Where `a` is fit once on the training split by least squares **on levels** and clipped to `[0, 1]`.

> Note: `a` is fit using `x_ec00_prev00`, `x_ec06`, and `y_ec00` (level targets). The baseline is then applied in delta space as shown above. This is the current implementation and should be reported as such.

---

## 5) Models (implemented)

Selected by `--model {ridge,xgb,both}` (default `both`):

- Ridge regression: `sklearn.linear_model.Ridge(alpha=1.0)` → `y_hat_ridge` (saved to `ridge.joblib`)
- XGBoost regression: `xgboost.XGBRegressor(...)` → `y_hat_xgb` (saved to `xgb.joblib`)

All models predict **delta** (`y_delta`).

---

## 6) Evaluation + artifacts (implemented)

Written to `--out-dir` (default: `artifacts/run_delta_001`):

- `metrics.csv`: MAE/RMSE per split for every prediction column (evaluated on `y_delta`)
- `metrics_by_lead.csv`: MAE/RMSE by exact `lead_hours` (val + test)
- `predictions_val.parquet` and `predictions_test.parquet`:
  - `asof_day, target_issue_day, timestamp, lead_hours, x_ec00_prev00, x_ec06, y_ec00, y_delta` + prediction columns
- `run_config.json`: full run configuration, including the chosen feature list and `blend_weight`
- `scaler.joblib`: `StandardScaler` fit on train features
- `ridge.joblib` and/or `xgb.joblib`

Optional plotting (`--make-sample-plots`, default enabled):

- `figures/sample_days/val/day_YYYY-MM-DD.html`
- `figures/sample_days/test/day_YYYY-MM-DD.html`

Plot controls implemented in the script include `--sample-x-axis {lead_hours,timestamp}`, `--n-sample-days`, `--max-lead-hours`, and `--sample-vline-lead-hours` (default 168h).

---

## 7) Inference (implemented, dataset-backed)

`--predict-asof-day YYYY-MM-DD` produces `predictions_asof_YYYY-MM-DD.parquet` by filtering the same parquet to `asof_day == YYYY-MM-DD` and running the trained model(s).

This is useful for repeatable offline inference, but it is **not** a full production workflow (it does not load raw EC00/EC06 runs or build a new feature grid).

---

## 8) Reporting deliverable: single HTML report (Plotly + tables)

The reporting goal is a **single HTML report** that combines Plotly charts, tables, and summary stats. This report should be generated from the **delta artifacts** in a run folder (e.g., `artifacts/run_delta_001`).

### 8.1) Required sections (delta-only)

1) **Executive summary (delta)**
   - Overall MAE/RMSE per model on val/test (from `metrics.csv`)
   - Best model by lead-regime: pre/post 168h (from `metrics_by_lead.csv` aggregated into bins)

2) **Core accuracy tables**
   - Overall metrics table (MAE/RMSE, `n`) by split and model
   - Lead-bin table (MAE/RMSE by lead bin) with defaults: `[0,24), [24,72), [72,168), [168,336), [336,720), 720+`

3) **Direction (sign) accuracy**
   - Report sign hit rate: `sign(y_delta) == sign(y_hat)`
   - Confusion matrix for sign (down/up) by lead regime and by month

4) **Magnitude skill**
   - Metrics conditioned on `|y_delta|` bins (e.g., 0–0.1, 0.1–0.5, 0.5–1.0, 1.0+)
   - Tail risk: `P(|error| > t)` for thresholds `t` (e.g., 0.1, 0.5, 1.0)

5) **Bias and distribution diagnostics**
   - Error distribution plots (box/violin) by model and lead regime
   - Mean error (bias) and median error by lead bin

6) **Stability over time**
   - Rolling-window MAE/RMSE over `target_issue_day` (e.g., 30-day rolling)
   - Plot to detect drift/regime shifts

7) **Sample-day storyboard**
   - Link to a curated subset of `figures/sample_days/*` plots for high-volatility days
   - Use consistent lead-hour axis and highlight 168h vertical line (if enabled)

---

## 9) “Infographics” to emphasize for leadership

These visuals should be prominent in the HTML report:

- **Delta skill vs EC06 delta baseline**: side-by-side bar chart of MAE/RMSE by lead regime
- **Sign agreement heatmap**: lead bin × month (color = hit rate)
- **Tail-risk panel**: bar chart of `P(|error| > t)` at key leads (e.g., 72h, 168h, 240h)
- **Top-N volatility days**: per-day line plots showing `y_delta` vs predictions across lead hours

---

## 10) Cross-run comparisons (current limitation)

`compare_artifacts.py` currently assumes **level-forecast** targets (`y_ec00`) and is **not delta-aware**. It will produce misleading results for delta runs because it evaluates `y_hat_*` against `y_ec00` instead of `y_delta`.

**Recommendation:** if cross-run leaderboarding is needed for delta runs, add a delta-aware reporting path keyed on:

- `run_config.json` contains `"target": "y_delta"`
- Evaluate all `y_hat_*` columns against `y_delta`
- Use the same lead-bin/regime reporting as the delta HTML report

---

## 11) Appendix: artifact schemas (delta)

**`predictions_val.parquet` and `predictions_test.parquet`**

Required columns:

- `asof_day`
- `target_issue_day`
- `timestamp`
- `lead_hours`
- `x_ec00_prev00`
- `x_ec06`
- `y_ec00`
- `y_delta`
- prediction columns: `y_hat_persistence`, `y_hat_ec06`, `y_hat_blend`, plus `y_hat_ridge`/`y_hat_xgb` if trained

**`metrics.csv`**

- `split` (train/val/test)
- `model` (prediction column name)
- `mae`, `rmse`, `n`

**`metrics_by_lead.csv`**

- `split` (val/test)
- `lead_hours`
- `model` (prediction column name)
- `mae`, `rmse`, `n`

---

## 12) Implementation notes for report generation (future work)

- The report should be generated from a single run folder (e.g., `artifacts/run_delta_001`).
- Plotly should be used for **tables and charts** in one HTML output.
- All plots should clearly indicate **delta units** and sign convention.
- Figures should be saved or embedded with consistent naming for reproducibility.
